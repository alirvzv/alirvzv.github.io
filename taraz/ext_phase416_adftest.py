"""Phase 416: adftest - augmented Dickey-Fuller unit-root test.

Regression: dy_t = det + gamma*y_{t-1} + sum_i c_i*dy_{t-i} + e_t.
H0: gamma = 0 (unit root); the t-statistic on gamma is compared
with Dickey-Fuller critical values from the MacKinnon (1991)
response surface CV(T) = phi_inf + phi1/T + phi2/T^2, and the
p-value interpolates those quantiles on a logit scale (tails
extrapolated), so it is an approximation, labelled as such.
Lag order is fixed with 'Lags', k or chosen by 'AIC'/'BIC' up to
the Schwert bound floor(12*(n/100)^(1/4)).
"""
import math


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]
    as_array = H["as_array"]
    text_of = H["text_of"]
    name_value = H["name_value"]
    multi_out = H["multi_out"]
    scalar = H["scalar"]
    StructArray = H["StructArray"]

    # MacKinnon response-surface coefficients (phi_inf, phi1, phi2)
    # at the 1%, 2.5%, 5%, 10% quantiles, by deterministic part.
    CV = {
        "ar": [(-2.56574, -2.2358, -3.627), (-2.23580, -1.4389, -2.809),
               (-1.93931, -0.3984, 0.0), (-1.61560, -0.1817, 0.0)],
        "ard": [(-3.43035, -6.5393, -16.786), (-3.12112, -4.3644, -11.234),
                (-2.86154, -2.8903, -4.234), (-2.56677, -1.5384, -2.809)],
        "ardtrend": [(-3.95877, -9.0531, -28.428),
                     (-3.66868, -6.4909, -18.512),
                     (-3.41049, -4.3904, -9.036),
                     (-3.12705, -2.5856, -3.925)],
    }
    QUANT = [0.01, 0.025, 0.05, 0.10]

    def err(msg):
        raise EvalError(msg)

    def num(x):
        return np.array([[float(x)]])

    def series(name, v):
        if text_of(v) is not None:
            err(f"{name}: سری باید بردار عددی باشد، نه رشته")
        arr = as_array(v)
        if not isinstance(arr, np.ndarray) or arr.ndim != 2 \
                or arr.size == 0 or min(arr.shape) != 1:
            err(f"{name}: سری بردار ناتهی است")
        if np.iscomplexobj(arr):
            if np.any(arr.imag != 0):
                err(f"{name}: سری باید حقیقی باشد")
            arr = arr.real
        y = arr.ravel().astype(float)
        if not np.all(np.isfinite(y)):
            err(f"{name}: سری باید متناهی باشد (NaN و Inf مجاز نیست)")
        return y

    def ols(X, dep):
        beta, *_ = np.linalg.lstsq(X, dep, rcond=None)
        resid = dep - X @ beta
        dof = len(dep) - X.shape[1]
        s2 = float(resid @ resid) / max(dof, 1)
        try:
            cov = s2 * np.linalg.inv(X.T @ X)
        except np.linalg.LinAlgError:
            cov = s2 * np.linalg.pinv(X.T @ X)
        return beta, resid, np.sqrt(np.maximum(np.diag(cov), 0.0)), s2

    def adf_fit(y, model, lags):
        dy = np.diff(y)
        n = len(y)
        rows = n - 1 - lags
        dep = dy[lags:]
        cols = []
        if model in ("ard", "ardtrend"):
            cols.append(np.ones(rows))
        if model == "ardtrend":
            cols.append(np.arange(lags + 2, n + 1, dtype=float))
        gi = len(cols)
        cols.append(y[lags:n - 1])
        for i in range(1, lags + 1):
            cols.append(dy[lags - i:n - 1 - i])
        X = np.column_stack(cols)
        beta, resid, se, s2 = ols(X, dep)
        k = X.shape[1]
        ll = -0.5 * rows * (math.log(2 * math.pi * s2) + 1)
        return {"gamma": float(beta[gi]), "se": float(se[gi]),
                "stat": float(beta[gi] / se[gi]) if se[gi] > 0
                else float("nan"),
                "resid": resid, "nobs": rows, "k": k,
                "aic": -2 * ll + 2 * k, "bic": -2 * ll + k * math.log(rows),
                "coef": beta}

    def pvalue(stat, crits):
        # logit-linear interpolation through the known quantiles.
        xs = np.array(crits)
        ys = np.log(np.array(QUANT) / (1 - np.array(QUANT)))
        if stat <= xs[0]:
            slope = (ys[1] - ys[0]) / (xs[1] - xs[0])
            logit = ys[0] + slope * (stat - xs[0])
        elif stat >= xs[-1]:
            slope = (ys[-1] - ys[-2]) / (xs[-1] - xs[-2])
            logit = ys[-1] + slope * (stat - xs[-1])
        else:
            logit = float(np.interp(stat, xs, ys))
        p = 1.0 / (1.0 + math.exp(-max(min(logit, 30.0), -30.0)))
        return min(max(p, 1e-6), 0.9999)

    def adftest(it, a):
        if not a:
            err("adftest یک ورودی می‌خواهد: [h, p, stat, info] "
                "= adftest(y)")
        y = series("adftest", a[0])
        n = len(y)
        if n < 20:
            err("adftest: دست‌کم 20 مشاهده لازم است")
        if y.std() == 0:
            err("adftest: سری ثابت است؛ ریشهٔ واحد معنا ندارد")
        opts = name_value("adftest", list(a[1:]),
                          ["Model", "Lags", "Alpha"])
        model = "ard"
        if "Model" in opts:
            mv = text_of(opts["Model"])
            if mv is None or mv.strip().lower() not in CV:
                err("adftest: Model یکی از 'ar' و 'ard' و "
                    "'ardtrend' است")
            model = mv.strip().lower()
        alpha = 0.05
        if "Alpha" in opts:
            try:
                alpha = float(scalar(opts["Alpha"]))
            except EvalError:
                err("adftest: Alpha عددی میان 0 و 1 است")
            if not 0 < alpha < 1:
                err("adftest: Alpha عددی میان 0 و 1 است")
        maxlag = int(math.floor(12 * (n / 100.0) ** 0.25))
        maxlag = max(0, min(maxlag, (n - 10) // 2))
        lags = None
        if "Lags" in opts:
            lv = opts["Lags"]
            lt = text_of(lv)
            if lt is not None:
                crit = lt.strip().lower()
                if crit not in ("aic", "bic"):
                    err("adftest: Lags عدد صحیح نامنفی یا 'AIC' "
                        "یا 'BIC' است")
                # Common sample for every candidate lag order.
                best = None
                for cand in range(maxlag + 1):
                    fit = adf_fit(y[maxlag - cand:], model, cand) \
                        if cand < maxlag else adf_fit(y, model, cand)
                    score = fit[crit]
                    if best is None or score < best[0]:
                        best = (score, cand)
                lags = best[1]
            else:
                try:
                    lf = float(scalar(lv))
                except EvalError:
                    err("adftest: Lags عدد صحیح نامنفی یا 'AIC' "
                        "یا 'BIC' است")
                if lf != int(lf) or lf < 0 or lf > (n - 10) // 2:
                    err("adftest: Lags عدد صحیح نامنفی و کوچک‌تر از "
                        "نصف طول سری است")
                lags = int(lf)
        if lags is None:
            lags = 0
        fit = adf_fit(y, model, lags)
        if not np.isfinite(fit["stat"]):
            err("adftest: رگرسیون تکین است؛ سری یا وقفه‌ها را "
                "بازبینی کنید")
        T = fit["nobs"]
        crits = [p0 + p1 / T + p2 / T ** 2
                 for p0, p1, p2 in CV[model]]
        p = pvalue(fit["stat"], crits)
        h = 1.0 if p < alpha else 0.0
        info = StructArray(
            ["model", "lags", "gamma", "se", "critVals", "critProbs",
             "nobs", "aic", "bic", "residuals", "alpha"],
            [[{"model": model, "lags": num(lags),
               "gamma": num(fit["gamma"]), "se": num(fit["se"]),
               "critVals": np.array([crits]),
               "critProbs": np.array([QUANT]),
               "nobs": num(T), "aic": num(fit["aic"]),
               "bic": num(fit["bic"]),
               "residuals": fit["resid"].reshape(-1, 1),
               "alpha": num(alpha)}]])
        return multi_out(it, [num(h), num(p), num(fit["stat"]), info])

    return {"adftest": (
        adftest,
        "[h, p, stat, info] = adftest(y, 'Model', 'ard', 'Lags', 'AIC')\n"
        "آزمون ریشهٔ واحد دیکی-فولر تعمیم‌یافته: رگرسیون Δy بر "
        "y وقفه‌دار و وقفه‌های Δy؛ فرض صفر ریشهٔ واحد است و h=1 "
        "یعنی رد آن (مانایی) در سطح Alpha (پیش‌فرض 0.05). Model "
        "یکی از 'ar' (بی‌ثابت) و 'ard' (ثابت، پیش‌فرض) و "
        "'ardtrend' (ثابت و روند) است؛ Lags عدد یا 'AIC'/'BIC' "
        "برای گزینش خودکار تا کران Schwert. مقادیر بحرانی از "
        "سطح پاسخ MacKinnon و p تقریب درون‌یابی همان چندک‌هاست؛ "
        "info شامل gamma و خطای معیار و مقادیر بحرانی 1 و 2.5 و "
        "5 و 10 درصد است.\n"
        "مثال: t = (1:200)'; [h, p, stat] = adftest(sin(t/3) + "
        "0.3*sin(37*t) + 0.2*cos(91*t), 'Lags', 'AIC')",
        (-1, 4), "مالی و اقتصادسنجی")}
