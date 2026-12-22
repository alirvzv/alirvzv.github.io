"""Phase 354: spectralcluster - spectral clustering.

Ng-Jordan-Weiss: similarity graph (kNN / epsilon / fully connected
RBF), symmetric normalised Laplacian, smallest-k eigenvectors,
row normalisation, deterministic seeded k-means in the embedding.
Finds non-convex clusters (rings, moons) that k-means on the raw
data cannot.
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

    def matrix(name, v, what="X"):
        if text_of(v) is not None:
            err(f"{name}: {what} ماتریس عددی است، نه رشته")
        try:
            a = as_array(v)
        except EvalError:
            err(f"{name}: {what} ماتریس عددی است")
        if not isinstance(a, np.ndarray) or a.ndim != 2 \
                or a.shape[0] == 0 or a.shape[1] == 0:
            err(f"{name}: {what} ماتریس دادهٔ ناتهی است "
                "(هر سطر یک مشاهده)")
        if np.iscomplexobj(a):
            if np.any(a.imag != 0):
                err(f"{name}: {what} باید حقیقی باشد")
            a = a.real
        a = np.asarray(a, dtype=float)
        if not np.all(np.isfinite(a)):
            err(f"{name}: {what} باید متناهی باشد (NaN و Inf نه)")
        return a

    def kmeans(Z, k, rng, replicates):
        n = Z.shape[0]
        best = None
        for _ in range(replicates):
            # k-means++ seeding
            centers = [Z[rng.integers(n)]]
            d2 = np.sum((Z - centers[0]) ** 2, axis=1)
            for _ in range(1, k):
                total = d2.sum()
                if total <= 0:
                    centers.append(Z[rng.integers(n)])
                else:
                    centers.append(Z[rng.choice(n, p=d2 / total)])
                d2 = np.minimum(
                    d2, np.sum((Z - centers[-1]) ** 2, axis=1))
            centers = np.array(centers)
            labels = np.zeros(n, dtype=int)
            for _ in range(300):
                dist = np.sum(
                    (Z[:, None, :] - centers[None, :, :]) ** 2,
                    axis=2)
                new_labels = np.argmin(dist, axis=1)
                if np.array_equal(new_labels, labels):
                    labels = new_labels
                    break
                labels = new_labels
                for c in range(k):
                    members = Z[labels == c]
                    if len(members):
                        centers[c] = members.mean(axis=0)
                    else:
                        centers[c] = Z[rng.integers(n)]
            inertia = float(np.sum(
                (Z - centers[labels]) ** 2))
            if best is None or inertia < best[0]:
                best = (inertia, labels.copy(), centers.copy())
        return best[1], best[2], best[0]

    def spectralcluster(it, a):
        if len(a) < 2:
            err("spectralcluster دو ورودی می‌خواهد: "
                "idx = spectralcluster(X, k)")
        X = matrix("spectralcluster", a[0])
        n, p = X.shape
        if n > 3000:
            err("spectralcluster: برای بیش از 3000 مشاهده اجرا "
                "نمی‌شود؛ نمونه بگیر")
        try:
            kv = float(scalar(a[1]))
        except EvalError:
            err("spectralcluster: k شمار خوشه‌ها، عدد صحیح مثبت "
                "است")
        if kv != int(kv) or kv < 1:
            err("spectralcluster: k شمار خوشه‌ها، عدد صحیح مثبت "
                "است")
        k = int(kv)
        if k > n:
            err("spectralcluster: k از شمار مشاهده‌ها بیشتر نیست")
        opts = name_value(
            "spectralcluster", list(a[2:]),
            ["SimilarityGraph", "NumNeighbors", "KernelScale",
             "Epsilon", "Seed", "Replicates"])
        graph = "knn"
        if "SimilarityGraph" in opts:
            t = text_of(opts["SimilarityGraph"])
            if t is None or t.strip().lower() not in (
                    "knn", "epsilon", "fully-connected",
                    "fullyconnected"):
                err("spectralcluster: SimilarityGraph یکی از "
                    "knn، epsilon و fully-connected است")
            graph = t.strip().lower()
            if graph == "fullyconnected":
                graph = "fully-connected"
        neighbors = min(10, n - 1)
        if "NumNeighbors" in opts:
            try:
                v = float(scalar(opts["NumNeighbors"]))
            except EvalError:
                err("spectralcluster: NumNeighbors عدد صحیح "
                    "مثبت است")
            if v != int(v) or v < 1 or v > n - 1:
                err("spectralcluster: NumNeighbors میان 1 و "
                    "شمار مشاهده‌ها منهای 1 است")
            neighbors = int(v)
        scale = None
        if "KernelScale" in opts:
            try:
                scale = float(scalar(opts["KernelScale"]))
            except EvalError:
                err("spectralcluster: KernelScale عدد مثبت است")
            if not scale > 0:
                err("spectralcluster: KernelScale عدد مثبت است")
        epsilon = None
        if "Epsilon" in opts:
            try:
                epsilon = float(scalar(opts["Epsilon"]))
            except EvalError:
                err("spectralcluster: Epsilon عدد مثبت است")
            if not epsilon > 0:
                err("spectralcluster: Epsilon عدد مثبت است")
        if graph == "epsilon" and epsilon is None:
            err("spectralcluster: گراف epsilon به گزینهٔ "
                "Epsilon نیاز دارد")
        seed = 0
        if "Seed" in opts:
            try:
                v = float(scalar(opts["Seed"]))
            except EvalError:
                err("spectralcluster: Seed عدد صحیح نامنفی است")
            if v != int(v) or v < 0:
                err("spectralcluster: Seed عدد صحیح نامنفی است")
            seed = int(v)
        replicates = 10
        if "Replicates" in opts:
            try:
                v = float(scalar(opts["Replicates"]))
            except EvalError:
                err("spectralcluster: Replicates عدد صحیح مثبت "
                    "است")
            if v != int(v) or v < 1:
                err("spectralcluster: Replicates عدد صحیح مثبت "
                    "است")
            replicates = int(v)
        sq = np.sum(X ** 2, axis=1)
        D2 = np.maximum(sq[:, None] + sq[None, :]
                        - 2.0 * (X @ X.T), 0.0)
        D = np.sqrt(D2)
        if scale is None:
            # Median distance to the NumNeighbors-th neighbour.
            kth = np.sort(D, axis=1)[:, neighbors]
            scale = float(np.median(kth[kth > 0])) \
                if np.any(kth > 0) else 1.0
        W = np.exp(-D2 / (2.0 * scale ** 2))
        np.fill_diagonal(W, 0.0)
        if graph == "knn":
            mask = np.zeros((n, n), dtype=bool)
            order = np.argsort(D, axis=1, kind="stable")
            for i in range(n):
                mask[i, order[i, 1:neighbors + 1]] = True
            mask = mask | mask.T
            W = np.where(mask, W, 0.0)
        elif graph == "epsilon":
            W = np.where(D <= epsilon, W, 0.0)
            np.fill_diagonal(W, 0.0)
        degree = W.sum(axis=1)
        if np.any(degree <= 0):
            err("spectralcluster: نقطهٔ منزوی در گراف شباهت "
                "هست؛ NumNeighbors یا Epsilon یا KernelScale را "
                "بیشتر کن")
        d_inv_sqrt = 1.0 / np.sqrt(degree)
        L = np.eye(n) - (d_inv_sqrt[:, None] * W) \
            * d_inv_sqrt[None, :]
        L = (L + L.T) / 2.0
        eigvals, eigvecs = np.linalg.eigh(L)
        U = eigvecs[:, :k]
        norms = np.linalg.norm(U, axis=1, keepdims=True)
        Z = U / np.where(norms == 0, 1.0, norms)
        rng = np.random.default_rng(seed)
        labels, centers, inertia = kmeans(Z, k, rng, replicates)
        # Relabel by first occurrence for determinism of names.
        mapping, nxt = {}, 1
        out = np.zeros(n)
        for i, lab in enumerate(labels):
            if lab not in mapping:
                mapping[lab] = nxt
                nxt += 1
            out[i] = mapping[lab]
        info = StructArray(
            ["Eigenvalues", "KernelScale", "NumClusters",
             "EmbeddingInertia"],
            [[{"Eigenvalues": eigvals[:k].reshape(-1, 1),
               "KernelScale": num(scale),
               "NumClusters": num(k),
               "EmbeddingInertia": num(inertia)}]])
        return multi_out(it, [out.reshape(-1, 1), info])

    return {"spectralcluster": (
        spectralcluster,
        "[idx, info] = spectralcluster(X, k, 'SimilarityGraph', "
        "'knn')\n"
        "خوشه‌بندی طیفی Ng-Jordan-Weiss: گراف شباهت knn "
        "(پیش‌فرض، با NumNeighbors) یا epsilon (با Epsilon) یا "
        "fully-connected با هستهٔ RBF و KernelScale (پیش‌فرض: "
        "میانهٔ فاصله تا همسایهٔ NumNeighborsام)؛ لاپلاسین "
        "نرمال‌شده، k بردار ویژهٔ کوچک‌ترین، نرمال‌سازی سطری و "
        "k-means با Seed تکرارپذیر. خوشه‌های نامحدب مانند حلقه "
        "و ماه را می‌یابد. info مقادیر ویژه و KernelScale را "
        "دارد.\n"
        "مثال: idx = spectralcluster([0 0;0.1 0;9 9;9.1 9], 2, "
        "'NumNeighbors', 1)",
        (-1, 2), "یادگیری ماشین")}
