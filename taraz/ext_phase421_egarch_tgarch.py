"""Phase 421: egarch and tgarch - asymmetric volatility models.

EGARCH(1,1) (Nelson): log s2_t = omega + beta*log s2_{t-1}
  + alpha*(|z_{t-1}| - sqrt(2/pi)) + gamma*z_{t-1}, z = e/s.
gamma < 0 is the leverage effect; no positivity constraints are
needed because the variance is modelled in logs.
TGARCH(1,1) (Zakoian): s_t = omega + a_pos*max(e_{t-1},0)
  + a_neg*max(-e_{t-1},0) + beta*s_{t-1}, a threshold model for
the conditional standard deviation itself.
Both are Gaussian MLE by multi-start Nelder-Mead on transformed
parameters; forecasts iterate the exact conditional expectation
recursions (EGARCH uses E|z| and E[z] = 0 under normality).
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

    SQRT_2_PI = math.sqrt(2.0 / math.pi)

    def err(msg):
        raise EvalError(msg)

    def num(x):
        return np.array([[float(x)]])

    def returns(name, a):
        if not a:
            err(f"{name} یک ورودی می‌خواهد: [params, loglik, info] "
                f"= {name}(r)")
        if text_of(a[0]) is not None:
            err(f"{name}: r بردار بازده عددی است، نه رشته")
        arr = as_array(a[0])
        if not isinstance(arr, np.ndarray) or arr.ndim != 2 \
                or arr.size == 0 or min(arr.shape) != 1:
            err(f"{name}: r بردار ناتهی است")
        if np.iscomplexobj(arr):
            if np.any(arr.imag != 0):
                err(f"{name}: r باید حقیقی باشد")
            arr = arr.real
        r = arr.ravel().astype(float)
        if not np.all(np.isfinite(r)):
            err(f"{name}: بازده‌ها باید متناهی باشند")
        if len(r) < 50:
            err(f"{name}: دست‌کم 50 مشاهده لازم است")
        if r.std() == 0:
            err(f"{name}: سری ثابت است؛ نوسانی نیست")
        opts = name_value(name, list(a[1:]), ["Horizon", "Mean"])
        horizon = 10
        if "Horizon" in opts:
            try:
                hv = float(scalar(opts["Horizon"]))
            except EvalError:
                err(f"{name}: Horizon عدد صحیح مثبت است")
            if hv != int(hv) or hv < 1:
                err(f"{name}: Horizon عدد صحیح مثبت است")
            horizon = int(hv)
        mean = float(r.mean())
        if "Mean" in opts:
            try:
                mean = float(scalar(opts["Mean"]))
            except EvalError:
                err(f"{name}: Mean عدد اسکالر است")
            if not np.isfinite(mean):
                err(f"{name}: Mean باید متناهی باشد")
        return r - mean, mean, horizon

    def logistic(v):
        if v >= 0:
            return 1.0 / (1.0 + math.exp(-v))
        ev = math.exp(v)
        return ev / (1.0 + ev)

    def fit(nll, starts):
        from scipy.optimize import minimize
        best = None
        for s in starts:
            res = minimize(nll, np.array(s, dtype=float),
                           method="Nelder-Mead",
                           options={"maxiter": 2500, "xatol": 1e-8,
                                    "fatol": 1e-8})
            if best is None or res.fun < best.fun:
                best = res
        return best

    def make_info(sigma, e, mean, persist, uncond_var, fc_var, ll):
        n = len(e)
        return StructArray(
            ["sigma", "stdResiduals", "persistence",
             "unconditionalVar", "forecastVar", "forecastSigma",
             "mean", "aic", "bic", "n"],
            [[{"sigma": sigma.reshape(-1, 1),
               "stdResiduals": (e / sigma).reshape(-1, 1),
               "persistence": num(persist),
               "unconditionalVar": num(uncond_var),
               "forecastVar": fc_var.reshape(-1, 1),
               "forecastSigma": np.sqrt(fc_var).reshape(-1, 1),
               "mean": num(mean), "aic": num(-2 * ll + 8),
               "bic": num(-2 * ll + 4 * math.log(n)),
               "n": num(n)}]])

    def egarch(it, a):
        e, mean, horizon = returns("egarch", a)
        n = len(e)
        var0 = float(e.var())
        logvar0 = math.log(var0)

        def unpack(theta):
            omega = theta[0]
            alpha = math.exp(min(max(theta[1], -12.0), 2.0))
            gamma = theta[2]
            beta = 0.999 * (2 * logistic(theta[3]) - 1)
            return omega, alpha, gamma, beta

        def logvars(params):
            omega, alpha, gamma, beta = params
            lv = np.empty(n)
            lv[0] = logvar0
            for t in range(1, n):
                z = e[t - 1] / math.exp(0.5 * lv[t - 1])
                lv[t] = (omega + beta * lv[t - 1]
                         + alpha * (abs(z) - SQRT_2_PI)
                         + gamma * z)
                if not -60 < lv[t] < 60:
                    lv[t] = max(min(lv[t], 60.0), -60.0)
            return lv

        def nll(theta):
            lv = logvars(unpack(theta))
            val = 0.5 * float(np.sum(math.log(2 * math.pi) + lv
                                     + e ** 2 / np.exp(lv)))
            return val if np.isfinite(val) else 1e100

        starts = []
        for alpha0, gamma0, beta0 in ((0.15, -0.08, 0.95),
                                      (0.1, 0.0, 0.9),
                                      (0.25, -0.15, 0.97),
                                      (0.05, 0.05, 0.8)):
            omega0 = (1 - beta0) * logvar0
            starts.append([omega0, math.log(alpha0), gamma0,
                           math.log((beta0 / 0.999 + 1)
                                    / (1 - beta0 / 0.999))])
        best = fit(nll, starts)
        omega, alpha, gamma, beta = unpack(best.x)
        params = np.array([omega, alpha, gamma, beta])
        ll = -float(best.fun)
        lv = logvars(params)
        sigma = np.exp(0.5 * lv)
        # Forecast: E[log s2] recursion, then lognormal mean with
        # the innovation variance of the log-variance process.
        z_last = e[-1] / sigma[-1]
        fc_lv = np.empty(horizon)
        fc_lv[0] = (omega + beta * lv[-1]
                    + alpha * (abs(z_last) - SQRT_2_PI)
                    + gamma * z_last)
        for h in range(1, horizon):
            fc_lv[h] = omega + beta * fc_lv[h - 1]
        innov_var = (alpha ** 2 * (1 - 2 / math.pi) + gamma ** 2)
        fc_var = np.empty(horizon)
        acc = 0.0
        for h in range(horizon):
            if h > 0:
                acc = beta ** 2 * acc + innov_var
            fc_var[h] = math.exp(fc_lv[h] + 0.5 * acc)
        uncond = (math.exp(omega / (1 - beta)
                           + 0.5 * innov_var / (1 - beta ** 2))
                  if abs(beta) < 1 else np.inf)
        info = make_info(sigma, e, mean, beta, uncond, fc_var, ll)
        return multi_out(it, [params.reshape(1, -1), num(ll), info])

    def tgarch(it, a):
        e, mean, horizon = returns("tgarch", a)
        n = len(e)
        sd0 = float(e.std())
        epos = np.maximum(e, 0.0)
        eneg = np.maximum(-e, 0.0)

        def unpack(theta):
            omega = math.exp(min(max(theta[0], -30.0), 10.0))
            a_pos = logistic(theta[1])
            a_neg = logistic(theta[2])
            beta = logistic(theta[3])
            return omega, a_pos, a_neg, beta

        from scipy.signal import lfilter

        def sigmas(params):
            omega, a_pos, a_neg, beta = params
            u = np.empty(n)
            u[0] = sd0
            u[1:] = omega + a_pos * epos[:-1] + a_neg * eneg[:-1]
            return lfilter([1.0], [1.0, -beta], u)

        def nll(theta):
            params = unpack(theta)
            persist = (params[1] + params[2]) / 2 * SQRT_2_PI \
                + params[3]
            if persist >= 1.5:
                return 1e10 + 1e6 * persist
            s = sigmas(params)
            if np.any(s <= 0) or not np.all(np.isfinite(s)):
                return 1e100
            return float(0.5 * np.sum(math.log(2 * math.pi)
                                      + 2 * np.log(s)
                                      + (e / s) ** 2))

        starts = []
        for ap0, an0, b0 in ((0.05, 0.12, 0.9), (0.08, 0.08, 0.85),
                             (0.02, 0.2, 0.92), (0.12, 0.04, 0.8)):
            persist = (ap0 + an0) / 2 * SQRT_2_PI + b0
            omega0 = max(sd0 * (1 - persist), sd0 * 1e-3)
            starts.append([math.log(omega0),
                           math.log(ap0 / (1 - ap0)),
                           math.log(an0 / (1 - an0)),
                           math.log(b0 / (1 - b0))])
        best = fit(nll, starts)
        omega, a_pos, a_neg, beta = unpack(best.x)
        params = np.array([omega, a_pos, a_neg, beta])
        ll = -float(best.fun)
        sigma = sigmas(params)
        # E[s] recursion: E[max(e,0)] = s/sqrt(2pi) under normality.
        persist = (a_pos + a_neg) / 2 * SQRT_2_PI + beta
        fc_s = np.empty(horizon)
        fc_s[0] = (omega + a_pos * epos[-1] + a_neg * eneg[-1]
                   + beta * sigma[-1])
        for h in range(1, horizon):
            fc_s[h] = omega + persist * fc_s[h - 1]
        fc_var = fc_s ** 2
        uncond = (omega / (1 - persist)) ** 2 if persist < 1 \
            else np.inf
        info = make_info(sigma, e, mean, persist, uncond,
                         fc_var, ll)
        return multi_out(it, [params.reshape(1, -1), num(ll), info])

    return {
        "egarch": (
            egarch,
            "[params, loglik, info] = egarch(r, 'Horizon', h)\n"
            "برآورد درست‌نمایی بیشینهٔ EGARCH(1,1) نلسون: "
            "params برابر [omega alpha gamma beta] و "
            "log(sigma^2) با شوک استاندارد z حرکت می‌کند؛ "
            "gamma منفی اثر اهرمی است (شوک منفی نوسان را بیش از "
            "شوک مثبت هم‌اندازه بالا می‌برد) و چون واریانس در "
            "لگاریتم مدل می‌شود قید مثبت‌بودن لازم نیست. info "
            "شامل sigma شرطی، ماندگاری beta، واریانس نامشروط و "
            "پیش‌بینی واریانس تا افق h است.\n"
            "مثال: [params, loglik, info] = egarch("
            "0.01*sin((1:300)') + 0.005*cos(3*(1:300)'))",
            (-1, 3), "مالی و اقتصادسنجی"),
        "tgarch": (
            tgarch,
            "[params, loglik, info] = tgarch(r, 'Horizon', h)\n"
            "برآورد درست‌نمایی بیشینهٔ TGARCH(1,1) زاکویان برای "
            "خود انحراف معیار شرطی: params برابر "
            "[omega aPos aNeg beta] است و شوک مثبت با ضریب aPos "
            "و شوک منفی با aNeg وارد sigma دورهٔ بعد می‌شود؛ "
            "aNeg بزرگ‌تر از aPos همان اثر اهرمی است. info شامل "
            "sigma شرطی، ماندگاری و پیش‌بینی واریانس تا افق h "
            "است.\n"
            "مثال: [params, loglik, info] = tgarch("
            "0.01*sin((1:300)') + 0.005*cos(3*(1:300)'))",
            (-1, 3), "مالی و اقتصادسنجی"),
    }
