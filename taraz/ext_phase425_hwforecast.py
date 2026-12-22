"""Phase 425: hwforecast - Holt-Winters with model selection.

Replacement topic: 'holtwinters' already exists in mr.BUILTINS
(fixed-parameter additive form).  This is the stronger variant:
additive or multiplicative seasonality, additive or damped trend,
smoothing parameters estimated by minimising one-step SSE
(multi-start Nelder-Mead), AICc selection under 'Seasonal',
'auto', and prediction intervals.  Initial level/trend/seasonal
indices come from the first two cycles (classical decomposition);
one-step errors are scored from the second cycle onward.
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

    def run_hw(y, m, seasonal, trend, alpha, beta, gamma, phi,
               horizon):
        n = len(y)
        first = y[:m].mean()
        second = y[m:2 * m].mean() if n >= 2 * m else first
        b = (second - first) / m if trend != "none" else 0.0
        level = first - b * (m - 1) / 2.0
        # Seasonal indices from detrended first two cycles.
        idx = np.zeros(m)
        cnt = np.zeros(m)
        for t in range(min(n, 2 * m)):
            base = level + b * t
            if seasonal == "multiplicative":
                idx[t % m] += y[t] / base if base != 0 else 1.0
            elif seasonal == "additive":
                idx[t % m] += y[t] - base
            cnt[t % m] += 1
        idx = idx / np.maximum(cnt, 1)
        if seasonal == "multiplicative":
            idx = idx / idx.mean()
        elif seasonal == "additive":
            idx = idx - idx.mean()
        else:
            idx = np.zeros(m)
        fitted = np.empty(n)
        resid = np.empty(n)
        l, bb = level, b
        s = idx.copy()
        for t in range(n):
            phase = t % m
            base = l + (phi * bb if trend != "none" else 0.0)
            if seasonal == "multiplicative":
                yhat = base * s[phase]
            elif seasonal == "additive":
                yhat = base + s[phase]
            else:
                yhat = base
            fitted[t] = yhat
            resid[t] = y[t] - yhat
            if seasonal == "multiplicative":
                l_new = alpha * (y[t] / s[phase]) \
                    + (1 - alpha) * base
                s_new = gamma * (y[t] / base) \
                    + (1 - gamma) * s[phase] if base != 0 \
                    else s[phase]
            elif seasonal == "additive":
                l_new = alpha * (y[t] - s[phase]) \
                    + (1 - alpha) * base
                s_new = gamma * (y[t] - base) \
                    + (1 - gamma) * s[phase]
            else:
                l_new = alpha * y[t] + (1 - alpha) * base
                s_new = 0.0
            if trend != "none":
                bb = beta * (l_new - l) + (1 - beta) * phi * bb
            l = l_new
            if seasonal != "none":
                s[phase] = s_new
        fc = np.empty(horizon)
        damp = 0.0
        for h in range(1, horizon + 1):
            damp += phi ** h if trend == "damped" else 1.0
            base = l + (damp * bb if trend != "none" else 0.0)
            phase = (n + h - 1) % m
            if seasonal == "multiplicative":
                fc[h - 1] = base * s[phase]
            elif seasonal == "additive":
                fc[h - 1] = base + s[phase]
            else:
                fc[h - 1] = base
        scored = resid[m:] if n > m else resid
        sse = float(scored @ scored)
        return {"fc": fc, "fitted": fitted, "resid": resid,
                "sse": sse, "level": l, "trend": bb,
                "seasonal_idx": s, "nscored": len(scored)}

    def hwforecast(it, a):
        if len(a) < 2:
            err("hwforecast دو ورودی می‌خواهد: [fc, info] = "
                "hwforecast(y, m)")
        if text_of(a[0]) is not None:
            err("hwforecast: y بردار عددی است، نه رشته")
        arr = as_array(a[0])
        if not isinstance(arr, np.ndarray) or arr.ndim != 2 \
                or arr.size == 0 or min(arr.shape) != 1:
            err("hwforecast: y بردار ناتهی است")
        if np.iscomplexobj(arr):
            if np.any(arr.imag != 0):
                err("hwforecast: y باید حقیقی باشد")
            arr = arr.real
        y = arr.ravel().astype(float)
        if not np.all(np.isfinite(y)):
            err("hwforecast: y باید متناهی باشد")
        try:
            mf = float(scalar(a[1]))
        except EvalError:
            err("hwforecast: m طول فصل، عدد صحیح دست‌کم 2 است")
        if mf != int(mf) or mf < 2:
            err("hwforecast: m طول فصل، عدد صحیح دست‌کم 2 است")
        m = int(mf)
        n = len(y)
        if n < 2 * m:
            err("hwforecast: دست‌کم دو فصل کامل تاریخچه لازم است")
        opts = name_value("hwforecast", list(a[2:]),
                          ["Horizon", "Seasonal", "Trend", "Params"])
        horizon = m
        if "Horizon" in opts:
            try:
                hv = float(scalar(opts["Horizon"]))
            except EvalError:
                err("hwforecast: Horizon عدد صحیح مثبت است")
            if hv != int(hv) or hv < 1:
                err("hwforecast: Horizon عدد صحیح مثبت است")
            horizon = int(hv)
        seasonal_opt = "auto"
        if "Seasonal" in opts:
            sv = text_of(opts["Seasonal"])
            if sv is None or sv.strip().lower() not in (
                    "auto", "additive", "multiplicative", "none"):
                err("hwforecast: Seasonal یکی از 'auto' و "
                    "'additive' و 'multiplicative' و 'none' است")
            seasonal_opt = sv.strip().lower()
        trend_opt = "auto"
        if "Trend" in opts:
            tv = text_of(opts["Trend"])
            if tv is None or tv.strip().lower() not in (
                    "auto", "additive", "damped", "none"):
                err("hwforecast: Trend یکی از 'auto' و 'additive' "
                    "و 'damped' و 'none' است")
            trend_opt = tv.strip().lower()
        fixed = None
        if "Params" in opts:
            parr = as_array(opts["Params"])
            if not isinstance(parr, np.ndarray) \
                    or parr.size not in (3, 4):
                err("hwforecast: Params بردار [alpha beta gamma] "
                    "یا [alpha beta gamma phi] است")
            fixed = parr.ravel().astype(float)
            if np.any(fixed[:3] < 0) or np.any(fixed[:3] > 1):
                err("hwforecast: alpha و beta و gamma در [0,1] اند")
            if len(fixed) == 4 and not 0 < fixed[3] <= 1:
                err("hwforecast: phi در (0,1] است")
        if seasonal_opt == "multiplicative" and np.any(y <= 0):
            err("hwforecast: فصل ضربی دادهٔ مثبت می‌خواهد")
        seasonals = ["additive", "multiplicative"] \
            if seasonal_opt == "auto" else [seasonal_opt]
        if np.any(y <= 0):
            seasonals = [s for s in seasonals
                         if s != "multiplicative"]
        trends = ["additive", "damped"] if trend_opt == "auto" \
            else [trend_opt]
        from scipy.optimize import minimize
        best = None
        for seasonal in seasonals:
            for trend in trends:
                def unpack(theta, trend=trend):
                    alpha = logistic(theta[0])
                    beta = logistic(theta[1]) \
                        if trend != "none" else 0.0
                    gamma = logistic(theta[2]) \
                        if seasonal != "none" else 0.0
                    phi = 0.8 + 0.2 * logistic(theta[3]) \
                        if trend == "damped" else 1.0
                    return alpha, beta, gamma, phi

                def sse_of(theta, seasonal=seasonal, trend=trend):
                    alpha, beta, gamma, phi = unpack(theta)
                    out = run_hw(y, m, seasonal, trend, alpha,
                                 beta, gamma, phi, 1)
                    return out["sse"] if np.isfinite(out["sse"]) \
                        else 1e100

                if fixed is not None:
                    alpha, beta, gamma = fixed[:3]
                    phi = fixed[3] if len(fixed) == 4 else (
                        0.9 if trend == "damped" else 1.0)
                    cand = (alpha, beta, gamma, phi)
                    sse = run_hw(y, m, seasonal, trend, *cand,
                                 1)["sse"]
                else:
                    res_best = None
                    for start in ((0.3, 0.1, 0.1), (0.6, 0.05, 0.3),
                                  (0.1, 0.02, 0.05)):
                        theta0 = [math.log(v / (1 - v))
                                  for v in start] + [0.0]
                        res = minimize(sse_of, np.array(theta0),
                                       method="Nelder-Mead",
                                       options={"maxiter": 2000,
                                                "xatol": 1e-9,
                                                "fatol": 1e-12})
                        if res_best is None \
                                or res.fun < res_best.fun:
                            res_best = res
                    cand = unpack(res_best.x)
                    sse = float(res_best.fun)
                kpar = 3 + (1 if trend == "damped" else 0) \
                    + m + 2
                nsc = n - m
                sigma2 = sse / max(nsc, 1)
                aic = nsc * math.log(max(sigma2, 1e-300)) + 2 * kpar
                aicc = aic + (2 * kpar * (kpar + 1)
                              / max(nsc - kpar - 1, 1))
                if best is None or aicc < best[0]:
                    best = (aicc, seasonal, trend, cand, sse)
        aicc, seasonal, trend, cand, sse = best
        alpha, beta, gamma, phi = cand
        out = run_hw(y, m, seasonal, trend, alpha, beta, gamma,
                     phi, horizon)
        nsc = out["nscored"]
        sigma = math.sqrt(sse / max(nsc - 3, 1))
        steps = np.arange(1, horizon + 1, dtype=float)
        se = sigma * np.sqrt(steps)
        info = StructArray(
            ["params", "seasonalModel", "trendModel",
             "seasonalIndices", "level", "trend", "fitted",
             "residuals", "sigma", "aicc", "lower80", "upper80",
             "lower95", "upper95"],
            [[{"params": np.array([[alpha, beta, gamma, phi]]),
               "seasonalModel": seasonal, "trendModel": trend,
               "seasonalIndices": out["seasonal_idx"].reshape(-1, 1),
               "level": num(out["level"]),
               "trend": num(out["trend"]),
               "fitted": out["fitted"].reshape(-1, 1),
               "residuals": out["resid"].reshape(-1, 1),
               "sigma": num(sigma), "aicc": num(aicc),
               "lower80": (out["fc"] - 1.2816 * se).reshape(-1, 1),
               "upper80": (out["fc"] + 1.2816 * se).reshape(-1, 1),
               "lower95": (out["fc"] - 1.96 * se).reshape(-1, 1),
               "upper95": (out["fc"] + 1.96 * se).reshape(-1, 1)}]])
        return multi_out(it, [out["fc"].reshape(-1, 1), info])

    return {"hwforecast": (
        hwforecast,
        "[fc, info] = hwforecast(y, m, 'Horizon', h)\n"
        "هموارسازی نمایی سه‌گانهٔ Holt-Winters با برآورد خودکار "
        "ضرایب: فصل جمعی یا ضربی و روند جمعی یا میرا (damped) با "
        "'Seasonal' و 'Trend' و گزینش AICc در حالت 'auto' "
        "(پیش‌فرض هر دو)؛ m طول فصل و دست‌کم دو فصل تاریخچه "
        "لازم است. 'Params' ضرایب [alpha beta gamma phi] را "
        "ثابت می‌کند. info شامل ضرایب برآوردی، مدل برگزیده، "
        "شاخص‌های فصلی، برازش و بازه‌های پیش‌بینی 80 و 95 درصد "
        "است. (گونهٔ قوی‌تر holtwinters موجود: برآورد ضرایب، "
        "فصل ضربی، روند میرا و گزینش مدل.)\n"
        "مثال: t = (1:48)'; [fc, info] = hwforecast("
        "100 + t + 10*sin(2*pi*t/12), 12, 'Horizon', 12)",
        (-1, 2), "مالی و اقتصادسنجی")}
