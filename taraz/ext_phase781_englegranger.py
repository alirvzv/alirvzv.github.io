"""Phase 781: englegranger -- Engle-Granger cointegration test.

Step 1: OLS y = a + b*x (the cointegrating regression; b is the
hedge ratio).  Step 2: augmented Dickey-Fuller regression on the
residuals with lag length chosen by BIC over a bounded range, no
constant (residuals are demeaned by construction).  Critical
values are MacKinnon's for the two-variable case with a constant
in the cointegrating regression: -3.90 / -3.34 / -3.04 at
1% / 5% / 10%.  info also gives the error-correction speed from an
AR(1) fit to the residuals and its half-life.
"""
import math


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]
    multi_out = H["multi_out"]
    StructArray = H["StructArray"]

    def num(x):
        return np.array([[float(x)]])

    def vector(v, name):
        try:
            arr = np.asarray(H["as_array"](v), dtype=float)
        except (EvalError, TypeError, ValueError):
            raise EvalError(
                f"englegranger: {name} بردار عددی است") from None
        if arr.size == 0 or min(arr.shape) != 1:
            raise EvalError(f"englegranger: {name} بردار ناتهی است")
        if not np.all(np.isfinite(arr)):
            raise EvalError(f"englegranger: {name} متناهی است")
        return arr.ravel()

    def englegranger(it, a):
        if len(a) not in (2, 3):
            raise EvalError(
                "englegranger دو یا سه ورودی می‌خواهد: [stat, info] "
                "= englegranger(y, x, maxLag)")
        y = vector(a[0], "y سری نخست")
        x = vector(a[1], "x سری دوم")
        if y.shape != x.shape:
            raise EvalError(
                "englegranger: y و x هم‌طول‌اند")
        n = len(y)
        if n < 30:
            raise EvalError(
                "englegranger: دست‌کم ۳۰ مشاهده لازم است")
        max_lag = int(min(12, math.floor(12 * (n / 100.0) ** 0.25)))
        if len(a) == 3:
            try:
                ml = float(H["scalar"](a[2]))
            except (EvalError, TypeError, ValueError):
                raise EvalError(
                    "englegranger: maxLag عدد صحیح است") from None
            if ml != int(ml) or not 0 <= ml <= 24:
                raise EvalError(
                    "englegranger: maxLag عدد صحیح میان ۰ و ۲۴ است")
            max_lag = int(ml)
        if np.var(x) == 0.0 or np.var(y) == 0.0:
            raise EvalError("englegranger: سری ثابت آزمون ندارد")
        design = np.column_stack([np.ones(n), x])
        coef, *_ = np.linalg.lstsq(design, y, rcond=None)
        intercept, hedge = float(coef[0]), float(coef[1])
        resid = y - design @ coef
        d_resid = np.diff(resid)
        # ADF on residuals, lag by BIC, common sample across lags.
        best = None
        for lag in range(max_lag + 1):
            start = max_lag
            target = d_resid[start:]
            cols = [resid[start:-1] if start else resid[:-1]]
            # resid level aligned with d_resid[start:]:
            cols[0] = resid[start:n - 1]
            for k in range(1, lag + 1):
                cols.append(d_resid[start - k:n - 1 - k])
            mat = np.column_stack(cols)
            beta_hat, *_ = np.linalg.lstsq(mat, target, rcond=None)
            errors = target - mat @ beta_hat
            rss = float(errors @ errors)
            m = len(target)
            bic = m * math.log(rss / m) + (lag + 1) * math.log(m)
            if best is None or bic < best[0]:
                dof = m - (lag + 1)
                sigma2 = rss / dof
                cov = sigma2 * np.linalg.inv(mat.T @ mat)
                se = math.sqrt(max(cov[0, 0], 0.0))
                stat = float(beta_hat[0] / se) if se > 0 else 0.0
                best = (bic, lag, stat, float(beta_hat[0]))
        _, lag, stat, adf_coef = best
        # AR(1) on residuals for error-correction speed/half-life.
        rho = float(resid[1:] @ resid[:-1]
                    / (resid[:-1] @ resid[:-1]))
        half_life = (math.log(0.5) / math.log(abs(rho))
                     if 0 < abs(rho) < 1 else math.inf)
        crit = np.array([-3.90, -3.34, -3.04])
        fields = ["hedgeRatio", "intercept", "adfLag",
                  "criticalValues", "cointegrated5pct",
                  "residuals", "errorCorrectionSpeed", "halfLife",
                  "residualStd"]
        row = {
            "hedgeRatio": num(hedge), "intercept": num(intercept),
            "adfLag": num(lag),
            "criticalValues": crit.reshape(1, -1),
            "cointegrated5pct": num(1.0 if stat < crit[1] else 0.0),
            "residuals": resid.reshape(1, -1),
            "errorCorrectionSpeed": num(rho - 1.0),
            "halfLife": num(half_life),
            "residualStd": num(float(resid.std(ddof=2))),
        }
        info = StructArray(fields, [[row]])
        return multi_out(it, [num(stat), info])

    return {
        "englegranger": (
            englegranger,
            "[stat, info] = englegranger(y, x, maxLag)\n"
            "آزمون هم‌انباشتگی انگل–گرنجر دوگامی: نخست رگرسیون "
            "هم‌انباشتگی y = a + b*x با b نسبت پوشش، سپس آزمون "
            "دیکی–فولر تعمیم‌یافته روی باقیمانده‌ها بی‌ثابت و با "
            "وقفهٔ برگزیده با BIC تا maxLag (پیش‌فرض قاعدهٔ "
            "Schwert). stat آمارهٔ ADF است و با مقادیر بحرانی "
            "مک‌کینون برای دو متغیر با ثابت، ‎-3.90 و ‎-3.34 و "
            "‎-3.04 در سطوح ۱ و ۵ و ۱۰ درصد، سنجیده می‌شود؛ "
            "کوچک‌تر از مقدار بحرانی یعنی هم‌انباشته. info نسبت "
            "پوشش، وقفه، حکم سطح ۵ درصد، سرعت تصحیح خطا و نیم‌عمر "
            "باقیمانده‌ها را می‌دهد.\n"
            "مثال: [stat, info] = englegranger(cumsum([0.3 -0.2 "
            "0.5 0.1 -0.4 0.2 0.6 -0.1 0.3 -0.5 0.4 0.2 -0.3 0.5 "
            "0.1 -0.2 0.4 -0.6 0.3 0.2 -0.1 0.5 -0.4 0.3 0.1 "
            "-0.2 0.6 -0.3 0.2 0.4]) + [0.1 -0.1 0.05 0 -0.05 "
            "0.08 -0.02 0.03 -0.04 0.06 -0.03 0.02 -0.01 0.04 "
            "-0.06 0.01 0.05 -0.02 0.03 -0.04 0.02 -0.05 0.06 "
            "-0.03 0.01 -0.02 0.04 -0.01 0.03 -0.05], cumsum([0.3 "
            "-0.2 0.5 0.1 -0.4 0.2 0.6 -0.1 0.3 -0.5 0.4 0.2 -0.3 "
            "0.5 0.1 -0.2 0.4 -0.6 0.3 0.2 -0.1 0.5 -0.4 0.3 0.1 "
            "-0.2 0.6 -0.3 0.2 0.4]))",
            (-1, 2), "مالی و اقتصادسنجی"),
    }
