"""Phase 214: kmeans2 (multi-start k-means) and silhouette.

Named kmeans2 because the core already provides kmeans; this variant
is deterministic by an explicit Seed, always runs several replicates
by default, and reports the mean silhouette as a fifth output.
"""


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]
    as_array = H["as_array"]
    text_of = H["text_of"]
    name_value = H["name_value"]
    multi_out = H["multi_out"]
    scalar = H["scalar"]

    def err(msg):
        raise EvalError(msg)

    def data(name, v):
        if text_of(v) is not None:
            err(f"{name}: X ماتریس دادهٔ عددی است، نه رشته")
        X = as_array(v)
        if not isinstance(X, np.ndarray) or X.ndim != 2:
            err(f"{name}: X ماتریس دوبعدی است (سطر مشاهده)")
        if np.iscomplexobj(X):
            if np.any(X.imag != 0):
                err(f"{name}: X باید حقیقی باشد")
            X = X.real
        X = X.astype(float)
        if X.shape[0] == 0 or X.shape[1] == 0:
            err(f"{name}: X ناتهی است")
        if not np.all(np.isfinite(X)):
            err(f"{name}: داده‌ها باید متناهی باشند (NaN و Inf نه)")
        return X

    def int_opt(name, opts, key, default, lo, hi=None):
        if key not in opts:
            return default
        try:
            v = float(scalar(opts[key]))
        except EvalError:
            err(f"{name}: {key} عدد صحیح اسکالر است")
        if v != int(v) or v < lo or (hi is not None and v > hi):
            err(f"{name}: {key} عدد صحیح "
                + (f"میان {lo} و {hi}" if hi is not None
                   else f"دست‌کم {lo}") + " است")
        return int(v)

    def distances(X, C, metric):
        if metric == "sqeuclidean":
            d = (np.sum(X ** 2, axis=1)[:, None]
                 - 2 * X @ C.T
                 + np.sum(C ** 2, axis=1)[None, :])
            return np.maximum(d, 0.0)
        return np.sum(np.abs(X[:, None, :] - C[None, :, :]), axis=2)

    def lloyd(X, C, metric, max_iter):
        n, k = X.shape[0], C.shape[0]
        idx = np.zeros(n, dtype=int)
        for _ in range(max_iter):
            D = distances(X, C, metric)
            new_idx = np.argmin(D, axis=1)
            new_C = C.copy()
            for j in range(k):
                members = X[new_idx == j]
                if len(members):
                    new_C[j] = members.mean(axis=0) \
                        if metric == "sqeuclidean" \
                        else np.median(members, axis=0)
                else:
                    # Empty cluster: restart at the point farthest
                    # from its own centre.
                    own = D[np.arange(n), new_idx]
                    new_C[j] = X[int(np.argmax(own))]
            if np.array_equal(new_idx, idx) and \
                    np.allclose(new_C, C):
                idx, C = new_idx, new_C
                break
            idx, C = new_idx, new_C
        D = distances(X, C, metric)
        idx = np.argmin(D, axis=1)
        # One last centre update so C matches the returned idx,
        # unless that would empty a cluster.
        for j in range(k):
            members = X[idx == j]
            if len(members):
                C[j] = members.mean(axis=0) \
                    if metric == "sqeuclidean" \
                    else np.median(members, axis=0)
        D = distances(X, C, metric)
        idx = np.argmin(D, axis=1)
        sumd = np.array([D[idx == j, j].sum() for j in range(k)])
        return idx, C, sumd, D, float(sumd.sum())

    def kmeanspp(X, k, rng, metric):
        n = X.shape[0]
        C = [X[int(rng.integers(n))]]
        closest = distances(X, np.array(C), metric).ravel()
        for _ in range(1, k):
            total = closest.sum()
            if total <= 0:
                C.append(X[int(rng.integers(n))])
            else:
                pick = int(rng.choice(n, p=closest / total))
                C.append(X[pick])
            d = distances(X, np.array([C[-1]]), metric).ravel()
            closest = np.minimum(closest, d)
        return np.array(C, dtype=float)

    def silhouette_values(X, idx):
        n = X.shape[0]
        labels = np.unique(idx)
        if len(labels) < 2:
            err("silhouette: دست‌کم دو خوشه لازم است")
        if len(labels) >= n:
            err("silhouette: شمار خوشه‌ها کمتر از شمار مشاهده‌هاست")
        # Pairwise Euclidean distances.
        sq = np.sum(X ** 2, axis=1)
        D = np.sqrt(np.maximum(sq[:, None] - 2 * X @ X.T
                               + sq[None, :], 0.0))
        s = np.zeros(n)
        for i in range(n):
            same = idx == idx[i]
            same[i] = False
            if not np.any(same):
                s[i] = 0.0  # singleton cluster: silhouette 0
                continue
            a_i = D[i, same].mean()
            b_i = min(D[i, idx == lab].mean()
                      for lab in labels if lab != idx[i])
            denom = max(a_i, b_i)
            s[i] = (b_i - a_i) / denom if denom > 0 else 0.0
        return s

    def kmeans2(it, a):
        if len(a) < 2:
            err("kmeans2 دو ورودی می‌خواهد: "
                "[idx, C, sumd, D, sil] = kmeans2(X, k)")
        X = data("kmeans2", a[0])
        n, p = X.shape
        try:
            kv = float(scalar(a[1]))
        except EvalError:
            err("kmeans2: k عدد صحیح اسکالر است")
        if kv != int(kv) or not 1 <= kv <= n:
            err("kmeans2: k عدد صحیح میان 1 و شمار سطرهای X است")
        k = int(kv)
        opts = name_value("kmeans2", list(a[2:]),
                          ["Replicates", "MaxIter", "Seed",
                           "Distance", "Start"])
        replicates = int_opt("kmeans2", opts, "Replicates", 5, 1,
                             1000)
        max_iter = int_opt("kmeans2", opts, "MaxIter", 100, 1,
                           100000)
        seed = int_opt("kmeans2", opts, "Seed", 1, 0)
        metric = "sqeuclidean"
        if "Distance" in opts:
            t = text_of(opts["Distance"])
            if t is None or t.strip().lower() not in (
                    "sqeuclidean", "cityblock"):
                err("kmeans2: Distance یکی از 'sqeuclidean' و "
                    "'cityblock' است")
            metric = t.strip().lower()
        start = None
        if "Start" in opts:
            t = text_of(opts["Start"])
            if t is not None:
                if t.strip().lower() not in ("plus", "sample"):
                    err("kmeans2: Start یکی از 'plus' و 'sample' "
                        "یا ماتریس مرکزهای آغازین k در p است")
                start = t.strip().lower()
            else:
                C0 = data("kmeans2", opts["Start"])
                if C0.shape != (k, p):
                    err(f"kmeans2: ماتریس Start باید {k} در {p} "
                        "باشد")
                start = C0
        rng = np.random.default_rng(seed)
        best = None
        runs = 1 if isinstance(start, np.ndarray) else replicates
        for _ in range(runs):
            if isinstance(start, np.ndarray):
                C0 = start.copy()
            elif start == "sample":
                pick = rng.choice(n, size=k, replace=False)
                C0 = X[pick].copy()
            else:
                C0 = kmeanspp(X, k, rng, metric)
            result = lloyd(X, C0, metric, max_iter)
            if best is None or result[4] < best[4] - 1e-12:
                best = result
        idx, C, sumd, D, _total = best
        sil = float(silhouette_values(X, idx).mean()) \
            if 1 < k < n else float("nan")
        return multi_out(it, [
            (idx + 1).astype(float).reshape(-1, 1), C,
            sumd.reshape(-1, 1), D, np.array([[sil]])])

    def silhouette(it, a):
        if len(a) != 2:
            err("silhouette دو ورودی می‌خواهد: "
                "[s, h] = silhouette(X, idx)")
        X = data("silhouette", a[0])
        if text_of(a[1]) is not None:
            err("silhouette: idx بردار برچسب عددی است")
        idx_arr = as_array(a[1])
        if not isinstance(idx_arr, np.ndarray) \
                or idx_arr.size != X.shape[0] \
                or min(idx_arr.shape) != 1:
            err("silhouette: idx برداری با یک برچسب برای هر سطر "
                "X است")
        idx = idx_arr.ravel().astype(float)
        if not np.all(np.isfinite(idx)):
            err("silhouette: برچسب‌ها متناهی‌اند")
        s = silhouette_values(X, idx)
        return multi_out(it, [s.reshape(-1, 1),
                              np.array([[float(s.mean())]])])

    cat = "آمار و احتمال"
    return {
        "kmeans2": (kmeans2,
                    "[idx, C, sumd, D, sil] = kmeans2(X, k)\n"
                    "خوشه‌بندی k-means با چند شروع: پیش‌فرض 5 بار با "
                    "بذر k-means++ اجرا و بهترین (کمترین مجموع "
                    "فاصلهٔ درون‌خوشه‌ای) نگه داشته می‌شود. idx "
                    "برچسب هر سطر، C مرکزها، sumd مجموع فاصلهٔ هر "
                    "خوشه، D فاصلهٔ هر نقطه تا هر مرکز و sil میانگین "
                    "سیلوئت است. گزینه‌ها: Replicates و MaxIter و "
                    "Seed (پیش‌فرض 1، پس نتیجه تکرارپذیر است) و "
                    "Distance ('sqeuclidean' پیش‌فرض یا 'cityblock' "
                    "با مرکز میانه) و Start ('plus' یا 'sample' یا "
                    "ماتریس مرکزهای آغازین). خوشهٔ خالی از دورترین "
                    "نقطه دوباره آغاز می‌شود. (نام kmeans در هسته "
                    "هست؛ این گونهٔ چندشروعی kmeans2 است.)\n"
                    "مثال: [idx, C, sumd, D, sil] = kmeans2("
                    "[0 0; 0.1 0; 5 5; 5.1 5], 2)",
                    (-1, 5), cat),
        "silhouette": (silhouette,
                       "[s, h] = silhouette(X, idx)\n"
                       "مقدار سیلوئت هر مشاهدهٔ X با برچسب خوشهٔ "
                       "idx: s(i) = (b-a)/max(a,b) که a میانگین "
                       "فاصله تا هم‌خوشه‌ای‌ها و b کمترین میانگین "
                       "فاصله تا خوشهٔ دیگر است؛ در بازهٔ [-1, 1] و "
                       "نزدیک 1 یعنی خوشه‌بندی نیک. h میانگین s "
                       "است و خوشهٔ تک‌عضوی s=0 می‌گیرد.\n"
                       "مثال: [s, h] = silhouette([0; 0.1; 5; 5.1], "
                       "[1; 1; 2; 2])",
                       (2, 2), cat),
    }
