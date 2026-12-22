"""Phase 286: kernelpca - kernel principal component analysis.

Replacement topic: the requested name 'pca' already exists in
mr.BUILTINS, so this phase adds the nonlinear generalisation instead.
The Gram matrix is centred in feature space, eigendecomposed, and the
scores are sqrt(lambda) * v (equivalently K_centred @ alpha with
alpha = v / sqrt(lambda)).  With a linear kernel this reproduces
ordinary PCA exactly, which the tests verify against the covariance
eigenvalues computed independently.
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

    def mat(name, v):
        if text_of(v) is not None:
            err(f"{name}: X ماتریس دادهٔ عددی است، نه رشته")
        a = as_array(v)
        if not isinstance(a, np.ndarray) or a.ndim != 2 or a.size == 0:
            err(f"{name}: X ماتریس دوبعدی ناتهی است "
                "(سطر مشاهده، ستون متغیر)")
        if np.iscomplexobj(a):
            if np.any(a.imag != 0):
                err(f"{name}: X باید حقیقی باشد")
            a = a.real
        a = a.astype(float)
        if not np.all(np.isfinite(a)):
            err(f"{name}: داده‌ها باید متناهی باشند (NaN و Inf نه)")
        return a

    def num(x):
        return np.array([[float(x)]])

    def opt_num(opts, key, default, lo=None, hi=None, integer=False):
        if key not in opts:
            return default
        try:
            v = float(scalar(opts[key]))
        except EvalError:
            err(f"kernelpca: {key} عدد اسکالر است")
        if not np.isfinite(v):
            err(f"kernelpca: {key} باید متناهی باشد")
        if integer and v != int(v):
            err(f"kernelpca: {key} عدد صحیح است")
        if lo is not None and v < lo:
            err(f"kernelpca: {key} دست‌کم {lo} است")
        if hi is not None and v > hi:
            err(f"kernelpca: {key} حداکثر {hi} است")
        return int(v) if integer else v

    def kernelpca(it, a):
        if not a:
            err("kernelpca یک ورودی می‌خواهد: [score, latent, "
                "explained, info] = kernelpca(X, 'Kernel', 'rbf')")
        X = mat("kernelpca", a[0])
        n, p = X.shape
        if n < 3:
            err("kernelpca: دست‌کم سه مشاهده لازم است")
        opts = name_value("kernelpca", list(a[1:]),
                          ["Kernel", "Gamma", "Degree", "Coef0",
                           "NumComponents"])
        kernel = "rbf"
        if "Kernel" in opts:
            t = text_of(opts["Kernel"])
            if t is None or t.strip().lower() not in (
                    "rbf", "linear", "poly", "polynomial"):
                err("kernelpca: Kernel یکی از 'rbf' و 'linear' و "
                    "'poly' است")
            kernel = t.strip().lower()
            if kernel == "polynomial":
                kernel = "poly"
        gamma = opt_num(opts, "Gamma", 1.0 / p, lo=0.0)
        if gamma == 0:
            err("kernelpca: Gamma باید مثبت باشد")
        degree = opt_num(opts, "Degree", 3, lo=1, integer=True)
        coef0 = opt_num(opts, "Coef0", 1.0)
        if kernel == "poly" and coef0 < 0:
            err("kernelpca: Coef0 برای هستهٔ چندجمله‌ای نامنفی است")
        k_req = opt_num(opts, "NumComponents", None, lo=1,
                        integer=True)

        G = X @ X.T
        if kernel == "linear":
            K = G
        elif kernel == "poly":
            K = (gamma * G + coef0) ** degree
        else:
            sq = np.diag(G)
            d2 = np.maximum(sq[:, None] + sq[None, :] - 2.0 * G, 0.0)
            K = np.exp(-gamma * d2)
        # Centre in feature space: Kc = H K H, H = I - 11'/n.
        Kc = K - K.mean(axis=0, keepdims=True) \
            - K.mean(axis=1, keepdims=True) + K.mean()
        Kc = (Kc + Kc.T) / 2.0
        w, v = np.linalg.eigh(Kc)
        order = np.argsort(w)[::-1]
        w = np.maximum(w[order], 0.0)
        v = v[:, order]
        tol = max(w[0], 1.0) * 1e-12
        rank = int(np.sum(w > tol))
        if rank == 0:
            err("kernelpca: همهٔ مشاهده‌ها یکسان‌اند؛ مؤلفه‌ای نیست")
        if k_req is not None and k_req > rank:
            err(f"kernelpca: NumComponents حداکثر رتبهٔ هسته "
                f"({rank}) است")
        k = k_req if k_req is not None else rank
        latent_all = w[:rank] / (n - 1)
        total = float(latent_all.sum())
        explained_all = 100.0 * latent_all / total
        # Deterministic sign: largest-|entry| of each score column > 0.
        score = v[:, :k] * np.sqrt(w[:k])
        alpha = v[:, :k] / np.sqrt(w[:k])
        for j in range(k):
            i = int(np.argmax(np.abs(score[:, j])))
            if score[i, j] < 0:
                score[:, j] = -score[:, j]
                alpha[:, j] = -alpha[:, j]
        info = StructArray(
            ["kernel", "gamma", "degree", "coef0", "alpha",
             "eigenvalues", "rank", "n", "cumExplained"],
            [[{
                "kernel": kernel,
                "gamma": num(gamma),
                "degree": num(degree),
                "coef0": num(coef0),
                "alpha": alpha,
                "eigenvalues": w[:rank].reshape(-1, 1),
                "rank": num(rank),
                "n": num(n),
                "cumExplained":
                    np.cumsum(explained_all)[:k].reshape(-1, 1),
            }]])
        return multi_out(it, [score,
                              latent_all[:k].reshape(-1, 1),
                              explained_all[:k].reshape(-1, 1),
                              info])

    return {"kernelpca": (
        kernelpca,
        "[score, latent, explained, info] = kernelpca(X, 'Kernel', "
        "'rbf', 'Gamma', g, 'NumComponents', k)\n"
        "تحلیل مؤلفهٔ اصلی هسته‌ای: ماتریس گرام در فضای ویژگی "
        "مرکززدایی و تجزیهٔ ویژه می‌شود؛ score نمرهٔ مشاهده‌ها، "
        "latent واریانس هر مؤلفه و explained درصد واریانس تبیین‌شده "
        "است. هسته‌ها: 'rbf' با پهنای Gamma (پیش‌فرض 1/p)، 'linear' "
        "(هم‌ارز PCA معمولی) و 'poly' با Degree و Coef0. info دارای "
        "alpha (ضرایب دوگان)، eigenvalues، rank و cumExplained است.\n"
        "مثال: [score, latent, explained] = kernelpca("
        "[0 0; 1 0; 0 1; 1 1; 2 1], 'Kernel', 'rbf', 'Gamma', 0.5)",
        (-1, 4), "آمار و احتمال")}
