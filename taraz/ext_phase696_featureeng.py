"""Phase 696: featureeng -- feature engineering pipeline.

[Z, info] = featureeng(X, 'Impute', 'median'|'mean'|'zero', ...
    'Clip', q, 'Log', tf, 'Polynomial', d, 'Standardize', tf)
Applied in order: missing values (NaN) are imputed per column,
columns are winsorised to the [q, 1-q] quantiles when Clip > 0, a
signed log1p transform log1p(|x|)*sign(x) is applied when Log is
true, polynomial features up to degree d (1 or 2, with interactions)
are appended, and finally columns are standardised (mean 0, std 1)
when Standardize is true.  info carries the generated column names,
the imputation values and the standardisation centre/scale so the
same transform can be audited.  Exact arithmetic, no randomness.
"""


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]
    multi_out = H["multi_out"]
    StructArray = H["StructArray"]
    CellArray = H["CellArray"]

    def num(x):
        return np.array([[float(x)]])

    def featureeng(it, a):
        if not a:
            raise EvalError("featureeng ماتریس می‌خواهد: "
                            "[Z, info] = featureeng(X)")
        X = np.asarray(H["as_array"](a[0]), dtype=float)
        if X.ndim == 1:
            X = X.reshape(-1, 1)
        if X.ndim != 2 or X.size == 0 or np.any(np.isinf(X)):
            raise EvalError("featureeng: X ماتریس حقیقی است "
                            "(NaN برای گمشده رواست)")
        opts = H["name_value"]("featureeng", a[1:], [
            "Impute", "Clip", "Log", "Polynomial", "Standardize"])
        impute = H["text_of"](opts["Impute"]).lower() \
            if "Impute" in opts else "median"
        if impute not in ("median", "mean", "zero"):
            raise EvalError("featureeng: Impute یکی از median و mean "
                            "و zero است")
        clip = float(H["scalar"](opts["Clip"])) if "Clip" in opts \
            else 0.0
        if not 0 <= clip < 0.5:
            raise EvalError("featureeng: Clip در [0,0.5) است")
        do_log = bool(H["scalar"](opts["Log"])) if "Log" in opts \
            else False
        degree = int(float(H["scalar"](opts["Polynomial"]))) \
            if "Polynomial" in opts else 1
        if degree not in (1, 2):
            raise EvalError("featureeng: Polynomial یا 1 یا 2 است")
        standardize = bool(H["scalar"](opts["Standardize"])) \
            if "Standardize" in opts else True

        Z = X.copy()
        n, p = Z.shape
        fill = np.zeros(p)
        n_missing = int(np.isnan(Z).sum())
        for j in range(p):
            col = Z[:, j]
            ok = ~np.isnan(col)
            if not ok.any():
                raise EvalError("featureeng: ستونی سراسر گمشده است")
            if impute == "median":
                fill[j] = np.median(col[ok])
            elif impute == "mean":
                fill[j] = col[ok].mean()
            col[~ok] = fill[j]
            Z[:, j] = col
        if clip > 0:
            lo = np.quantile(Z, clip, axis=0)
            hi = np.quantile(Z, 1 - clip, axis=0)
            Z = np.clip(Z, lo, hi)
        if do_log:
            Z = np.sign(Z) * np.log1p(np.abs(Z))
        names = [f"x{j + 1}" for j in range(p)]
        if degree == 2:
            extra, extra_names = [], []
            for j in range(p):
                for k in range(j, p):
                    extra.append(Z[:, j] * Z[:, k])
                    extra_names.append(
                        f"x{j + 1}^2" if j == k
                        else f"x{j + 1}*x{k + 1}")
            Z = np.column_stack([Z] + extra)
            names += extra_names
        centre = np.zeros(Z.shape[1])
        scale = np.ones(Z.shape[1])
        if standardize:
            centre = Z.mean(0)
            scale = Z.std(0)
            scale = np.where(scale > 0, scale, 1.0)
            Z = (Z - centre) / scale
        fields = ["names", "imputeValues", "missing", "centre",
                  "scale", "degree"]
        row = {"names": CellArray([[nm] for nm in names]),
               "imputeValues": fill.reshape(1, -1),
               "missing": num(n_missing),
               "centre": centre.reshape(1, -1),
               "scale": scale.reshape(1, -1),
               "degree": num(degree)}
        info = StructArray(fields, [[row]])
        return multi_out(it, [Z, info])

    return {"featureeng": (
        featureeng,
        "[Z, info] = featureeng(X, 'Polynomial', 2, 'Standardize', true)\n"
        "مهندسی ویژگی با ترتیب ثابت: جایگزینی گمشده‌ها (NaN) با میانه "
        "یا میانگین یا صفر هر ستون، برش وینزوری به چندک‌های [q, 1-q] "
        "با 'Clip'، تبدیل لگاریتمی علامت‌دار با 'Log'، ویژگی‌های "
        "چندجمله‌ای تا درجهٔ 2 با برهم‌کنش‌ها، و استانداردسازی ستون‌ها. "
        "info نام ستون‌های ساخته‌شده، مقدارهای جایگزینی و مرکز و "
        "مقیاس استانداردسازی را دارد تا تبدیل بازبینی‌پذیر باشد.\n"
        "مثال: [Z, info] = featureeng([1 2; 3 4; 5 6], "
        "'Polynomial', 2)",
        (-1, 2), "یادگیری ماشین")}
