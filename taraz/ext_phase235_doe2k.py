"""Phase 235: 2^k factorial design - effects and ANOVA."""

def register(H):
    np = H["np"]
    EvalError = H["EvalError"]

    def _mat(v, what):
        a = H["as_array"](v)
        if isinstance(a, str):
            raise EvalError(f"doe2k: {what} باید عددی باشد")
        a = np.asarray(a)
        if np.iscomplexobj(a):
            if np.any(np.imag(a) != 0):
                raise EvalError(f"doe2k: {what} باید حقیقی باشد")
            a = np.real(a)
        a = np.asarray(a, dtype=float)
        if a.ndim != 2 or a.size == 0:
            raise EvalError(f"doe2k: {what} باید ماتریس ناتهی باشد")
        if not np.all(np.isfinite(a)):
            raise EvalError(f"doe2k: {what} نباید NaN یا Inf داشته باشد")
        return a

    def doe2k(it, a):
        if len(a) != 2:
            raise EvalError("doe2k دو ورودی می‌خواهد: doe2k(X, y)")
        X = _mat(a[0], "X (ماتریس طرح کدشده)")
        y_mat = _mat(a[1], "y (پاسخ‌ها)")
        if min(y_mat.shape) != 1:
            raise EvalError("doe2k: y باید بردار باشد")
        y = y_mat.ravel()
        n, k = X.shape
        if y.size != n:
            raise EvalError(
                f"doe2k: شمار پاسخ‌ها ({y.size}) با سطرهای X ({n}) "
                "نمی‌خواند")
        if not 1 <= k <= 10:
            raise EvalError("doe2k: شمار عامل‌ها k میان 1 و 10 است")
        if not np.all(np.abs(np.abs(X) - 1) < 1e-12):
            raise EvalError(
                "doe2k: هر درایهٔ X باید ‎-1 یا ‎+1 باشد (سطح کدشده)")
        X = np.sign(X)
        cells = 2 ** k
        if n % cells != 0:
            raise EvalError(
                f"doe2k: طرح عاملی کامل 2^{k}={cells} خانه دارد و شمار "
                "اجراها باید مضربی از آن باشد")
        reps = n // cells
        # Every corner exactly `reps` times: map rows to cell indices.
        bits = ((X > 0).astype(int)
                * (2 ** np.arange(k))).sum(axis=1)
        counts = np.bincount(bits, minlength=cells)
        if not np.all(counts == reps):
            raise EvalError(
                "doe2k: هر ترکیب سطوح باید دقیقاً به یک اندازه تکرار "
                "شود (طرح عاملی کامل متوازن)")
        grand = float(y.mean())
        total_ss = float(np.sum((y - grand) ** 2))
        # Pure error from replicates within cells.
        sse = 0.0
        for c in range(cells):
            cell_y = y[bits == c]
            sse += float(np.sum((cell_y - cell_y.mean()) ** 2))
        df_error = n - cells
        mse = sse / df_error if df_error > 0 else np.nan
        try:
            from scipy import stats as _stats
        except Exception:  # pragma: no cover - scipy is a stated dep
            _stats = None
        rows = []
        names = []
        letters = "ABCDEFGHIJ"
        for mask in range(1, cells):
            cols = [j for j in range(k) if mask & (1 << j)]
            contrast_col = np.prod(X[:, cols], axis=1)
            contrast = float(contrast_col @ y)
            effect = contrast / (reps * 2 ** (k - 1))
            ss = contrast ** 2 / (reps * cells)
            if df_error > 0 and mse > 0:
                f_stat = ss / mse
                p_val = float(_stats.f.sf(f_stat, 1, df_error)) \
                    if _stats is not None else np.nan
            elif df_error > 0 and mse == 0:
                f_stat = np.inf if ss > 0 else np.nan
                p_val = 0.0 if ss > 0 else np.nan
            else:
                f_stat = np.nan
                p_val = np.nan
            rows.append([float(mask), effect, ss, ss, f_stat, p_val])
            names.append("".join(letters[j] for j in cols))
        table = np.array(rows, dtype=float)
        fields = ["termNames", "grandMean", "totalSS", "errorSS",
                  "dfError", "mse", "replicates", "numFactors"]
        summary = H["StructArray"](fields, [[{
            "termNames": H["CellArray"]([names]),
            "grandMean": np.array([[grand]]),
            "totalSS": np.array([[total_ss]]),
            "errorSS": np.array([[sse]]),
            "dfError": np.array([[float(df_error)]]),
            "mse": np.array([[float(mse)]]),
            "replicates": np.array([[float(reps)]]),
            "numFactors": np.array([[float(k)]]),
        }]])
        effects = table[:, 1].reshape(1, -1)
        return H["multi_out"](it, [table, effects, summary])

    help_text = (
        "[table, effects, summary] = doe2k(X, y)\n"
        "طرح عاملی کامل 2^k: X ماتریس طرح با سطوح کدشدهٔ ‎-1 و ‎+1 "
        "(هر ستون یک عامل، هر ترکیب سطوح به یک اندازه تکرار) و y پاسخ "
        "هر اجرا. برای هر اثر اصلی و برهم‌کنش، کنتراست، اثر (میانگین "
        "پاسخ در سطح بالا منهای پایین) و مجموع مربعات حساب می‌شود؛ با "
        "تکرار، خطای خالص درون خانه‌ها F و p هر اثر را می‌دهد و بی‌تکرار "
        "F و p برابر NaN است. ستون‌های table: [کد دودویی اثر (1=A، 2=B، "
        "3=AB)، اثر، SS، MS، F، p] و نام اثرها در summary.termNames است.\n"
        "مثال: [t, e, s] = doe2k([-1 -1; 1 -1; -1 1; 1 1], "
        "[10 14 12 20])")
    return {"doe2k": (doe2k, help_text, (2, 3),
                      "جعبه‌ابزار مهندسی صنایع")}
