"""Phase 213: pca2 - principal component analysis.

Named pca2 because the core already provides pca; this variant adds
standardized (correlation-based) PCA and a cumulative-explained
output.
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

    def truthy(name, v, opt):
        if isinstance(v, str):
            t = v.strip().lower()
            if t in ("true", "on", "yes"):
                return True
            if t in ("false", "off", "no"):
                return False
            err(f"{name}: گزینهٔ {opt} درست/نادرست است")
        try:
            return bool(scalar(v))
        except EvalError:
            err(f"{name}: گزینهٔ {opt} درست/نادرست است")

    def pca2(it, a):
        if not a:
            err("pca2 یک ورودی می‌خواهد: "
                "[coeff, score, latent, tsquared, explained, mu] "
                "= pca2(X)")
        if text_of(a[0]) is not None:
            err("pca2: X ماتریس دادهٔ عددی است، نه رشته")
        X = as_array(a[0])
        if not isinstance(X, np.ndarray) or X.ndim != 2:
            err("pca2: X ماتریس دادهٔ دوبعدی است (سطر مشاهده، "
                "ستون متغیر)")
        if np.iscomplexobj(X):
            if np.any(X.imag != 0):
                err("pca2: X باید حقیقی باشد")
            X = X.real
        X = X.astype(float)
        n, p = X.shape
        if n < 2 or p < 1:
            err("pca2: دست‌کم دو مشاهده و یک متغیر لازم است")
        if not np.all(np.isfinite(X)):
            err("pca2: داده‌ها باید متناهی باشند (NaN و Inf نه)")
        opts = name_value("pca2", list(a[1:]),
                          ["NumComponents", "Centered",
                           "Standardize", "Algorithm"])
        centered = truthy("pca2", opts["Centered"], "Centered") \
            if "Centered" in opts else True
        standardize = truthy("pca2", opts["Standardize"],
                             "Standardize") \
            if "Standardize" in opts else False
        algorithm = "svd"
        if "Algorithm" in opts:
            t = text_of(opts["Algorithm"])
            if t is None or t.strip().lower() not in ("svd", "eig"):
                err("pca2: Algorithm یکی از 'svd' و 'eig' است")
            algorithm = t.strip().lower()
        num = p
        if "NumComponents" in opts:
            try:
                nv = float(scalar(opts["NumComponents"]))
            except EvalError:
                err("pca2: NumComponents عدد صحیح اسکالر است")
            if nv != int(nv) or not 1 <= nv <= p:
                err("pca2: NumComponents عدد صحیح میان 1 و شمار "
                    "ستون‌های X است")
            num = int(nv)
        mu = X.mean(axis=0)
        Xc = X - mu if centered else X.copy()
        scale = np.ones(p)
        if standardize:
            if not centered:
                err("pca2: Standardize مرکززدایی می‌خواهد؛ "
                    "'Centered', false با آن نمی‌خواند")
            scale = X.std(axis=0, ddof=1)
            if np.any(scale == 0):
                err("pca2: ستون ثابت را نمی‌توان استاندارد کرد "
                    "(انحراف معیار صفر)")
            Xc = Xc / scale
        if algorithm == "svd":
            _, s, vt = np.linalg.svd(Xc, full_matrices=True)
            coeff = vt.T
            latent = np.zeros(p)
            latent[:len(s)] = s ** 2 / (n - 1)
        else:
            cov = (Xc.T @ Xc) / (n - 1)
            w, v = np.linalg.eigh((cov + cov.T) / 2)
            order = np.argsort(w)[::-1]
            latent = np.maximum(w[order], 0.0)
            coeff = v[:, order]
        # Deterministic sign: largest-|entry| of each column positive.
        for j in range(p):
            k = int(np.argmax(np.abs(coeff[:, j])))
            if coeff[k, j] < 0:
                coeff[:, j] = -coeff[:, j]
        score = Xc @ coeff
        total = float(latent.sum())
        explained = 100.0 * latent / total if total > 0 \
            else np.zeros(p)
        cumexplained = np.cumsum(explained)
        keep = latent > (latent.max() if p else 0.0) * 1e-12
        tsquared = np.sum(score[:, keep] ** 2 / latent[keep],
                          axis=1) if np.any(keep) else np.zeros(n)
        return multi_out(it, [
            coeff[:, :num], score[:, :num],
            latent[:num].reshape(-1, 1),
            tsquared.reshape(-1, 1),
            explained[:num].reshape(-1, 1),
            mu.reshape(1, -1),
            cumexplained[:num].reshape(-1, 1),
            scale.reshape(1, -1)])

    return {
        "pca2": (pca2,
                 "[coeff, score, latent, tsquared, explained, mu, "
                 "cumexplained, scale] = pca2(X)\n"
                 "تحلیل مؤلفهٔ اصلی دادهٔ X (سطر مشاهده): ستون‌های "
                 "coeff بردارهای مؤلفه‌ها به ترتیب واریانس کاهشی، "
                 "score تصویر مشاهده‌های مرکززدوده، latent مقادیر "
                 "ویژهٔ کوواریانس، tsquared آمارهٔ Hotelling هر "
                 "مشاهده، explained و cumexplained درصد و درصد "
                 "تجمعی واریانس، mu میانگین ستون‌ها و scale مقیاس "
                 "استانداردسازی است. گزینه‌ها: NumComponents و "
                 "Centered (پیش‌فرض true) و Standardize (پیش‌فرض "
                 "false؛ true یعنی PCA روی همبستگی) و Algorithm "
                 "('svd' یا 'eig'). علامت هر مؤلفه چنان ثابت است که "
                 "بزرگ‌ترین درایهٔ coeff مثبت باشد. (نام pca در "
                 "هسته هست؛ این گونهٔ استانداردشونده pca2 است.)\n"
                 "مثال: [coeff, score, latent, tsquared, explained] "
                 "= pca2([1 2; 2 4; 3 6; 4 8])",
                 (-1, 8), "آمار و احتمال"),
    }
