"""Phase 287: dbscan - density-based clustering.

Replacement topic: the requested name 'kmeans' already exists in
mr.BUILTINS.  DBSCAN needs no preset cluster count, follows chains of
dense points (non-convex clusters) and labels sparse points as noise
(-1), which k-means cannot do.  A point is core when at least minpts
points (itself included) lie within epsilon; clusters are the
connected components of core points plus their border points.
"""


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]
    as_array = H["as_array"]
    text_of = H["text_of"]
    name_value = H["name_value"]
    multi_out = H["multi_out"]
    scalar = H["scalar"]
    StructArray = H["StructArray"]

    def err(msg):
        raise EvalError(msg)

    def num(x):
        return np.array([[float(x)]])

    def dbscan(it, a):
        if len(a) < 3:
            err("dbscan سه ورودی می‌خواهد: [idx, info] = "
                "dbscan(X, epsilon, minpts)")
        if text_of(a[0]) is not None:
            err("dbscan: X ماتریس دادهٔ عددی است، نه رشته")
        X = as_array(a[0])
        if not isinstance(X, np.ndarray) or X.ndim != 2 \
                or X.size == 0:
            err("dbscan: X ماتریس دوبعدی ناتهی است "
                "(سطر مشاهده، ستون متغیر)")
        if np.iscomplexobj(X):
            if np.any(X.imag != 0):
                err("dbscan: X باید حقیقی باشد")
            X = X.real
        X = X.astype(float)
        if not np.all(np.isfinite(X)):
            err("dbscan: داده‌ها باید متناهی باشند (NaN و Inf نه)")
        n, p = X.shape
        try:
            eps = float(scalar(a[1]))
            minpts_f = float(scalar(a[2]))
        except EvalError:
            err("dbscan: epsilon و minpts عدد اسکالرند")
        if not np.isfinite(eps) or eps <= 0:
            err("dbscan: epsilon باید مثبت باشد")
        if minpts_f != int(minpts_f) or minpts_f < 1:
            err("dbscan: minpts عدد صحیح مثبت است")
        minpts = int(minpts_f)
        opts = name_value("dbscan", list(a[3:]), ["Distance"])
        dist = "euclidean"
        if "Distance" in opts:
            t = text_of(opts["Distance"])
            if t is None or t.strip().lower() not in (
                    "euclidean", "cityblock", "cosine",
                    "chebychev", "chebyshev"):
                err("dbscan: Distance یکی از 'euclidean' و "
                    "'cityblock' و 'cosine' و 'chebychev' است")
            dist = t.strip().lower()

        if dist == "euclidean":
            G = X @ X.T
            sq = np.diag(G)
            D = np.sqrt(np.maximum(
                sq[:, None] + sq[None, :] - 2.0 * G, 0.0))
        elif dist == "cityblock":
            D = np.abs(X[:, None, :] - X[None, :, :]).sum(axis=2)
        elif dist in ("chebychev", "chebyshev"):
            D = np.abs(X[:, None, :] - X[None, :, :]).max(axis=2)
        else:  # cosine distance 1 - cos
            norms = np.linalg.norm(X, axis=1)
            if np.any(norms == 0):
                err("dbscan: فاصلهٔ کسینوسی برای بردار صفر "
                    "تعریف نمی‌شود")
            Xn = X / norms[:, None]
            D = 1.0 - np.clip(Xn @ Xn.T, -1.0, 1.0)
            np.fill_diagonal(D, 0.0)

        neighbours = [np.flatnonzero(D[i] <= eps) for i in range(n)]
        core = np.array([len(nb) >= minpts for nb in neighbours])
        idx = np.zeros(n, dtype=int)  # 0 unvisited, -1 noise, >0 label
        label = 0
        for i in range(n):
            if idx[i] != 0:
                continue
            if not core[i]:
                idx[i] = -1  # may later be claimed as a border point
                continue
            label += 1
            idx[i] = label
            stack = list(neighbours[i])
            while stack:
                j = stack.pop()
                if idx[j] == -1:
                    idx[j] = label  # border point, do not expand
                    continue
                if idx[j] != 0:
                    continue
                idx[j] = label
                if core[j]:
                    stack.extend(neighbours[j].tolist())
        sizes = np.array([np.sum(idx == c)
                          for c in range(1, label + 1)], dtype=float)
        info = StructArray(
            ["nClusters", "nNoise", "corePoints", "clusterSizes",
             "epsilon", "minpts", "distance"],
            [[{
                "nClusters": num(label),
                "nNoise": num(np.sum(idx == -1)),
                "corePoints": core.astype(float).reshape(-1, 1),
                "clusterSizes": sizes.reshape(-1, 1),
                "epsilon": num(eps),
                "minpts": num(minpts),
                "distance": dist,
            }]])
        return multi_out(it, [idx.astype(float).reshape(-1, 1), info])

    return {"dbscan": (
        dbscan,
        "[idx, info] = dbscan(X, epsilon, minpts, 'Distance', d)\n"
        "خوشه‌بندی چگالی‌محور DBSCAN: نقطه‌ای هسته است که دست‌کم "
        "minpts نقطه (با خودش) در شعاع epsilon داشته باشد؛ خوشه‌ها "
        "از زنجیرهٔ نقاط هسته ساخته می‌شوند و نقاط کم‌چگالی برچسب "
        "‎-1‎ (نویز) می‌گیرند. شمار خوشه‌ها از پیش لازم نیست و شکل "
        "خوشه می‌تواند نامحدب باشد. Distance یکی از 'euclidean' "
        "(پیش‌فرض)، 'cityblock'، 'chebychev' و 'cosine' است. info "
        "دارای nClusters و nNoise و corePoints و clusterSizes است.\n"
        "مثال: [idx, info] = dbscan([0 0; 0.1 0; 0 0.1; 5 5; 5.1 5; "
        "5 5.1; 9 0], 0.5, 3)",
        (-1, 2), "آمار و احتمال")}
