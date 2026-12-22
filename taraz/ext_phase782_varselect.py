"""Phase 782: varselect and grangercausality -- VAR lag order and
Granger causality.

varmodel estimates a VAR(p) at a given p and vecm the error-
correction form; this phase adds the model-selection step:
varselect fits VAR(0..maxLag) by OLS on a common sample and
reports AIC/BIC/HQ per lag with the BIC choice, and
grangercausality(y, x, p) runs the F-test of x's lags in the
y equation of a bivariate VAR(p) (with the reverse direction
reported too, so feedback is visible in one call).
"""
import math


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]
    multi_out = H["multi_out"]
    StructArray = H["StructArray"]

    def num(x):
        return np.array([[float(x)]])

    def matrix(v, name):
        try:
            arr = np.asarray(H["as_array"](v), dtype=float)
        except (EvalError, TypeError, ValueError):
            raise EvalError(f"{name}: ماتریس عددی است") from None
        if arr.ndim != 2 or arr.size == 0:
            raise EvalError(f"{name}: ماتریس ناتهی است")
        if not np.all(np.isfinite(arr)):
            raise EvalError(f"{name}: داده‌ها متناهی‌اند")
        return arr

    def vector(v, name):
        arr = matrix(v, name)
        if min(arr.shape) != 1:
            raise EvalError(f"{name}: بردار است")
        return arr.ravel()

    def lag_int(v, name, lo, hi):
        try:
            x = float(H["scalar"](v))
        except (EvalError, TypeError, ValueError):
            raise EvalError(f"{name}: عدد صحیح است") from None
        if x != int(x) or not lo <= x <= hi:
            raise EvalError(
                f"{name}: عدد صحیح میان {lo} و {hi} است")
        return int(x)

    def var_design(Y, p, start):
        n, k = Y.shape
        target = Y[start:]
        cols = [np.ones((n - start, 1))]
        for lag in range(1, p + 1):
            cols.append(Y[start - lag:n - lag])
        return np.hstack(cols), target

    def varselect(it, a):
        if len(a) not in (1, 2):
            raise EvalError(
                "varselect یک یا دو ورودی می‌خواهد: [bestLag, info] "
                "= varselect(Y, maxLag)")
        Y = matrix(a[0], "varselect Y")
        n, k = Y.shape
        if k < 2:
            raise EvalError(
                "varselect: دست‌کم دو سری لازم است (ستون‌های Y)")
        max_lag = lag_int(a[1], "varselect maxLag", 1, 24) \
            if len(a) == 2 else 8
        if n - max_lag < k * max_lag + 10:
            raise EvalError(
                "varselect: مشاهده برای این maxLag کم است")
        aic, bic, hq, logdet = [], [], [], []
        m = n - max_lag
        for p in range(max_lag + 1):
            design, target = var_design(Y, p, max_lag)
            coef, *_ = np.linalg.lstsq(design, target, rcond=None)
            resid = target - design @ coef
            sigma = resid.T @ resid / m
            sign, ld = np.linalg.slogdet(sigma)
            if sign <= 0:
                raise EvalError(
                    "varselect: کوواریانس باقیمانده تکین است")
            n_params = k * (k * p + 1)
            logdet.append(ld)
            aic.append(ld + 2.0 * n_params / m)
            bic.append(ld + math.log(m) * n_params / m)
            hq.append(ld + 2.0 * math.log(math.log(m))
                      * n_params / m)
        fields = ["aic", "bic", "hq", "logDetSigma", "bestLagAic",
                  "bestLagBic", "bestLagHq", "maxLag"]
        row = {
            "aic": np.array([aic]), "bic": np.array([bic]),
            "hq": np.array([hq]),
            "logDetSigma": np.array([logdet]),
            "bestLagAic": num(int(np.argmin(aic))),
            "bestLagBic": num(int(np.argmin(bic))),
            "bestLagHq": num(int(np.argmin(hq))),
            "maxLag": num(max_lag),
        }
        info = StructArray(fields, [[row]])
        return multi_out(it, [num(int(np.argmin(bic))), info])

    def granger_one(y, x, p):
        from scipy import stats as _stats
        n = len(y)
        target = y[p:]
        cols_u = [np.ones(n - p)]
        cols_r = [np.ones(n - p)]
        for lag in range(1, p + 1):
            cols_u.append(y[p - lag:n - lag])
            cols_r.append(y[p - lag:n - lag])
        for lag in range(1, p + 1):
            cols_u.append(x[p - lag:n - lag])
        mat_u = np.column_stack(cols_u)
        mat_r = np.column_stack(cols_r)
        coef_u, *_ = np.linalg.lstsq(mat_u, target, rcond=None)
        coef_r, *_ = np.linalg.lstsq(mat_r, target, rcond=None)
        rss_u = float(((target - mat_u @ coef_u) ** 2).sum())
        rss_r = float(((target - mat_r @ coef_r) ** 2).sum())
        dof = (n - p) - (2 * p + 1)
        if rss_u <= 0 or dof <= 0:
            raise EvalError(
                "grangercausality: برازش کامل یا درجهٔ آزادی "
                "نامثبت است")
        f_stat = ((rss_r - rss_u) / p) / (rss_u / dof)
        p_value = float(_stats.f.sf(f_stat, p, dof))
        return f_stat, p_value

    def grangercausality(it, a):
        if len(a) not in (2, 3):
            raise EvalError(
                "grangercausality دو یا سه ورودی می‌خواهد: [F, "
                "info] = grangercausality(y, x, p)")
        y = vector(a[0], "grangercausality y")
        x = vector(a[1], "grangercausality x")
        if y.shape != x.shape:
            raise EvalError("grangercausality: y و x هم‌طول‌اند")
        p = lag_int(a[2], "grangercausality p", 1, 24) \
            if len(a) == 3 else 2
        if len(y) < 4 * p + 10:
            raise EvalError(
                "grangercausality: مشاهده برای این p کم است")
        if np.var(y) == 0.0 or np.var(x) == 0.0:
            raise EvalError("grangercausality: سری ثابت آزمون ندارد")
        f_stat, p_value = granger_one(y, x, p)
        f_rev, p_rev = granger_one(x, y, p)
        fields = ["pValue", "reverseF", "reversePValue", "lags",
                  "causes5pct"]
        row = {
            "pValue": num(p_value), "reverseF": num(f_rev),
            "reversePValue": num(p_rev), "lags": num(p),
            "causes5pct": num(1.0 if p_value < 0.05 else 0.0),
        }
        info = StructArray(fields, [[row]])
        return multi_out(it, [num(f_stat), info])

    return {
        "varselect": (
            varselect,
            "[bestLag, info] = varselect(Y, maxLag)\n"
            "انتخاب مرتبهٔ وقفهٔ VAR: مدل‌های VAR(0) تا "
            "VAR(maxLag) (پیش‌فرض ۸) با OLS روی نمونهٔ مشترک "
            "برازش و معیارهای AIC و BIC و HQ از لگاریتم دترمینان "
            "کوواریانس باقیمانده ساخته می‌شوند؛ سطر زمان و ستون "
            "متغیر است. bestLag انتخاب BIC است و info هر سه "
            "معیار و انتخاب هر یک را برای همهٔ وقفه‌ها می‌دهد تا "
            "اختلاف معیارها دیده شود.\n"
            "مثال: [bestLag, info] = varselect([0.5 0.2; 0.4 0.3; "
            "0.6 0.25; 0.45 0.35; 0.55 0.3; 0.5 0.28; 0.48 0.32; "
            "0.52 0.27; 0.47 0.31; 0.53 0.29; 0.49 0.33; 0.51 "
            "0.26; 0.46 0.3; 0.54 0.28; 0.5 0.34; 0.48 0.27; "
            "0.52 0.31; 0.47 0.29; 0.53 0.32; 0.49 0.28; 0.51 "
            "0.3; 0.46 0.27; 0.54 0.33; 0.5 0.29; 0.48 0.31; "
            "0.52 0.28; 0.47 0.32; 0.53 0.27; 0.49 0.3; 0.51 "
            "0.29], 4)",
            (-1, 2), "مالی و اقتصادسنجی"),
        "grangercausality": (
            grangercausality,
            "[F, info] = grangercausality(y, x, p)\n"
            "آزمون علیت گرنجر x به سوی y با p وقفه (پیش‌فرض ۲): "
            "آمارهٔ F حذف وقفه‌های x از معادلهٔ y در VAR(p) "
            "دومتغیره و مقدار p آن. info جهت وارونه (y به سوی x) "
            "را هم می‌دهد تا بازخورد دوطرفه در یک فراخوانی دیده "
            "شود و causes5pct حکم سطح پنج درصد است.\n"
            "مثال: [F, info] = grangercausality([0.5 0.4 0.6 0.45 "
            "0.55 0.5 0.48 0.52 0.47 0.53 0.49 0.51 0.46 0.54 0.5 "
            "0.48 0.52 0.47 0.53 0.49 0.51 0.46 0.54 0.5 0.48 "
            "0.52 0.47 0.53 0.49 0.51], [0.2 0.3 0.25 0.35 0.3 "
            "0.28 0.32 0.27 0.31 0.29 0.33 0.26 0.3 0.28 0.34 "
            "0.27 0.31 0.29 0.32 0.28 0.3 0.27 0.33 0.29 0.31 "
            "0.28 0.32 0.27 0.3 0.29], 2)",
            (-1, 2), "مالی و اقتصادسنجی"),
    }
