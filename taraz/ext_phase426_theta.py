"""Phase 426: theta - Theta method and automatic ETS selection.

Theta (Assimakopoulos & Nikolopoulos): deseasonalise with
classical multiplicative indices when a period is given, then
average the theta=0 line (OLS linear trend extrapolated) and
the theta=2 line Z2_t = 2*y_t - (a + b*t) forecast flat by
simple exponential smoothing; reseasonalise.  'Method', 'ets'
selects among SES, Holt, damped Holt and additive Holt-Winters
by AICc.  'auto' (default) picks theta vs ETS by holdout
validation on the last block, then refits on all data.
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

    def err(msg):
        raise EvalError(msg)

    def num(x):
        return np.array([[float(x)]])

    def logistic(v):
        if v >= 0:
            return 1.0 / (1.0 + math.exp(-v))
        ev = math.exp(v)
        return ev / (1.0 + ev)

    def seasonal_indices(y, m):
        # Classical multiplicative indices via centred moving
        # average (2 x m for even m).
        n = len(y)
        if m % 2 == 0:
            w = np.ones(m + 1) / m
            w[0] = w[-1] = 0.5 / m
            trend = np.convolve(y, w, mode="valid")
            offset = m // 2
        else:
            w = np.ones(m) / m
            trend = np.convolve(y, w, mode="valid")
            offset = m // 2
        ratio = y[offset:offset + len(trend)] / trend
        idx = np.zeros(m)
        for j in range(m):
            vals = [ratio[i] for i in range(len(ratio))
                    if (i + offset) % m == j]
            idx[j] = np.mean(vals) if vals else 1.0
        return idx / idx.mean()

    def ses_fit(y, alpha_fixed=None):
        from scipy.optimize import minimize_scalar

        def run(alpha):
            level = y[0]
            sse = 0.0
            fitted = np.empty(len(y))
            for t in range(len(y)):
                fitted[t] = level
                if t > 0:
                    sse += (y[t] - level) ** 2
                level = alpha * y[t] + (1 - alpha) * level
            return level, sse, fitted

        if alpha_fixed is not None:
            level, sse, fitted = run(alpha_fixed)
            return alpha_fixed, level, sse, fitted
        res = minimize_scalar(lambda a: run(a)[1],
                              bounds=(0.001, 0.999),
                              method="bounded")
        level, sse, fitted = run(float(res.x))
        return float(res.x), level, sse, fitted

    def theta_forecast(y, m, horizon, alpha_fixed=None):
        n = len(y)
        if m > 1 and np.all(y > 0):
            idx = seasonal_indices(y, m)
            yd = y / idx[np.arange(n) % m]
        elif m > 1:
            idx = np.ones(m)
            yd = y.copy()
        else:
            idx = np.ones(1)
            yd = y.copy()
        t = np.arange(1, n + 1, dtype=float)
        b, a = np.polyfit(t, yd, 1)
        z2 = 2 * yd - (a + b * t)
        alpha, level2, sse, _ = ses_fit(z2, alpha_fixed)
        fc = np.empty(horizon)
        for h in range(1, horizon + 1):
            z0 = a + b * (n + h)
            fc[h - 1] = 0.5 * (z0 + level2)
            if m > 1:
                fc[h - 1] *= idx[(n + h - 1) % m]
        # In-sample one-step residuals on the deseasonalised
        # scale, for the interval width.
        resid = np.diff(yd)
        sigma = float(np.std(resid)) / math.sqrt(2) if n > 2 else 0.0
        return fc, {"alpha": alpha, "slope": float(b),
                    "intercept": float(a), "indices": idx,
                    "sigma": sigma}

    def ets_run(y, m, kind, params, horizon):
        n = len(y)
        alpha = params[0]
        beta = params[1] if kind != "ses" else 0.0
        gamma = params[2] if kind == "hw" else 0.0
        phi = params[3] if kind == "damped" else 1.0
        level = y[0]
        trend = (y[min(m, n - 1)] - y[0]) / max(min(m, n - 1), 1) \
            if kind != "ses" else 0.0
        s = np.zeros(m)
        if kind == "hw":
            idx = seasonal_indices(y, m) if np.all(y > 0) \
                else np.ones(m)
            base = y[:m].mean()
            s = (idx - 1.0) * base
            level = base
        fitted = np.empty(n)
        sse = 0.0
        for t in range(n):
            phase = t % m
            yhat = level + phi * trend + (s[phase]
                                          if kind == "hw" else 0.0)
            fitted[t] = yhat
            if t >= (m if kind == "hw" else 1):
                sse += (y[t] - yhat) ** 2
            l_new = alpha * (y[t] - (s[phase] if kind == "hw"
                                     else 0.0)) \
                + (1 - alpha) * (level + phi * trend)
            if kind == "hw":
                s[phase] = gamma * (y[t] - level - phi * trend) \
                    + (1 - gamma) * s[phase]
            if kind != "ses":
                trend = beta * (l_new - level) \
                    + (1 - beta) * phi * trend
            level = l_new
        fc = np.empty(horizon)
        damp = 0.0
        for h in range(1, horizon + 1):
            damp += phi ** h if kind == "damped" else 1.0
            fc[h - 1] = level + damp * trend + (
                s[(n + h - 1) % m] if kind == "hw" else 0.0)
        nsc = n - (m if kind == "hw" else 1)
        return fc, sse, nsc, fitted

    def ets_forecast(y, m, horizon):
        from scipy.optimize import minimize
        kinds = ["ses", "holt", "damped"]
        if m > 1 and len(y) >= 2 * m:
            kinds.append("hw")
        best = None
        for kind in kinds:
            npar = {"ses": 2, "holt": 4, "damped": 5,
                    "hw": 4 + m}[kind]

            def unpack(theta, kind=kind):
                alpha = logistic(theta[0])
                beta = logistic(theta[1]) if kind != "ses" else 0.0
                gamma = logistic(theta[2]) if kind == "hw" else 0.0
                phi = 0.8 + 0.2 * logistic(theta[3]) \
                    if kind == "damped" else 1.0
                return [alpha, beta, gamma, phi]

            def sse_of(theta, kind=kind):
                _, sse, _, _ = ets_run(y, m, kind, unpack(theta), 1)
                return sse if np.isfinite(sse) else 1e100

            res_best = None
            for start in ((0.3, 0.1, 0.1), (0.7, 0.05, 0.3)):
                theta0 = [math.log(v / (1 - v)) for v in start] \
                    + [0.0]
                res = minimize(sse_of, np.array(theta0),
                               method="Nelder-Mead",
                               options={"maxiter": 1500,
                                        "xatol": 1e-9,
                                        "fatol": 1e-12})
                if res_best is None or res.fun < res_best.fun:
                    res_best = res
            params = unpack(res_best.x)
            fc, sse, nsc, fitted = ets_run(y, m, kind, params,
                                           horizon)
            sigma2 = sse / max(nsc, 1)
            aic = nsc * math.log(max(sigma2, 1e-300)) + 2 * npar
            aicc = aic + 2 * npar * (npar + 1) \
                / max(nsc - npar - 1, 1)
            if best is None or aicc < best[0]:
                best = (aicc, kind, params, fc, sse, nsc)
        aicc, kind, params, fc, sse, nsc = best
        sigma = math.sqrt(sse / max(nsc - 2, 1))
        return fc, {"alpha": params[0], "slope": float("nan"),
                    "intercept": float("nan"),
                    "indices": np.ones(max(m, 1)), "sigma": sigma,
                    "etsModel": kind, "aicc": aicc}

    def theta(it, a):
        if not a:
            err("theta یک ورودی می‌خواهد: [fc, info] = theta(y, "
                "'Period', 12)")
        if text_of(a[0]) is not None:
            err("theta: y بردار عددی است، نه رشته")
        arr = as_array(a[0])
        if not isinstance(arr, np.ndarray) or arr.ndim != 2 \
                or arr.size == 0 or min(arr.shape) != 1:
            err("theta: y بردار ناتهی است")
        if np.iscomplexobj(arr):
            if np.any(arr.imag != 0):
                err("theta: y باید حقیقی باشد")
            arr = arr.real
        y = arr.ravel().astype(float)
        if not np.all(np.isfinite(y)):
            err("theta: y باید متناهی باشد")
        n = len(y)
        if n < 10:
            err("theta: دست‌کم 10 مشاهده لازم است")
        opts = name_value("theta", list(a[1:]),
                          ["Horizon", "Period", "Method", "Alpha"])
        horizon = 10
        if "Horizon" in opts:
            try:
                hv = float(scalar(opts["Horizon"]))
            except EvalError:
                err("theta: Horizon عدد صحیح مثبت است")
            if hv != int(hv) or hv < 1:
                err("theta: Horizon عدد صحیح مثبت است")
            horizon = int(hv)
        period = 1
        if "Period" in opts:
            try:
                pf = float(scalar(opts["Period"]))
            except EvalError:
                err("theta: Period عدد صحیح دست‌کم 1 است")
            if pf != int(pf) or pf < 1:
                err("theta: Period عدد صحیح دست‌کم 1 است")
            period = int(pf)
        if period > 1 and n < 2 * period:
            err("theta: برای فصل‌زدایی دست‌کم دو دوره لازم است")
        method = "auto"
        if "Method" in opts:
            mv = text_of(opts["Method"])
            if mv is None or mv.strip().lower() not in (
                    "auto", "theta", "ets"):
                err("theta: Method یکی از 'auto' و 'theta' و "
                    "'ets' است")
            method = mv.strip().lower()
        alpha_fixed = None
        if "Alpha" in opts:
            try:
                alpha_fixed = float(scalar(opts["Alpha"]))
            except EvalError:
                err("theta: Alpha در (0,1] است")
            if not 0 < alpha_fixed <= 1:
                err("theta: Alpha در (0,1] است")
        chosen = method
        holdout_rmse = np.array([np.nan, np.nan])
        if method == "auto":
            hold = min(max(period, 6), n // 4)
            if hold >= 3 and n - hold >= max(10, 2 * period):
                train, test = y[:-hold], y[-hold:]
                fc_t, _ = theta_forecast(train, period, hold,
                                         alpha_fixed)
                fc_e, _ = ets_forecast(train, period, hold)
                holdout_rmse = np.array([
                    float(np.sqrt(np.mean((fc_t - test) ** 2))),
                    float(np.sqrt(np.mean((fc_e - test) ** 2)))])
                chosen = "theta" if holdout_rmse[0] \
                    <= holdout_rmse[1] else "ets"
            else:
                chosen = "theta"
        if chosen == "theta":
            fc, meta = theta_forecast(y, period, horizon,
                                      alpha_fixed)
            ets_model = ""
        else:
            fc, meta = ets_forecast(y, period, horizon)
            ets_model = meta["etsModel"]
        steps = np.arange(1, horizon + 1, dtype=float)
        se = meta["sigma"] * np.sqrt(steps)
        info = StructArray(
            ["method", "etsModel", "alpha", "slope",
             "seasonalIndices", "sigma", "holdoutRmse",
             "lower80", "upper80", "lower95", "upper95"],
            [[{"method": chosen, "etsModel": ets_model,
               "alpha": num(meta["alpha"]),
               "slope": num(meta["slope"]),
               "seasonalIndices": meta["indices"].reshape(-1, 1),
               "sigma": num(meta["sigma"]),
               "holdoutRmse": holdout_rmse.reshape(1, -1),
               "lower80": (fc - 1.2816 * se).reshape(-1, 1),
               "upper80": (fc + 1.2816 * se).reshape(-1, 1),
               "lower95": (fc - 1.96 * se).reshape(-1, 1),
               "upper95": (fc + 1.96 * se).reshape(-1, 1)}]])
        return multi_out(it, [fc.reshape(-1, 1), info])

    return {"theta": (
        theta,
        "[fc, info] = theta(y, 'Period', 12, 'Horizon', 12)\n"
        "روش تتا و ETS خودکار: 'Method' برابر 'theta' روش "
        "Assimakopoulos-Nikolopoulos است (فصل‌زدایی کلاسیک، "
        "میانگین خط روند خطی و خط تتای 2 با هموارسازی ساده، "
        "بازفصلی‌سازی) و 'ets' گزینش AICc میان SES و Holt و "
        "Holt میرا و Holt-Winters جمعی؛ 'auto' (پیش‌فرض) با "
        "اعتبارسنجی بلوک پایانی میان تتا و ETS برمی‌گزیند و روی "
        "همهٔ داده بازبرازش می‌کند. 'Alpha' ضریب هموارسازی تتا "
        "را ثابت می‌کند. info روش برگزیده و خطای بلوک نگه‌داشته "
        "و بازه‌های پیش‌بینی را دارد.\n"
        "مثال: t = (1:72)'; [fc, info] = theta("
        "100 + 0.5*t + 8*sin(2*pi*t/12), 'Period', 12, "
        "'Horizon', 12)",
        (-1, 2), "مالی و اقتصادسنجی")}
