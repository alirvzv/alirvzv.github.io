"""Phase 297: gjrgarch - GJR-GARCH(1,1) volatility model.

Replacement topic: the requested name 'garch' already exists in
mr.BUILTINS (phase 186).  The GJR extension adds leverage: negative
shocks raise next-period variance by alpha+gamma, positive by alpha.
sigma2_t = omega + (alpha + gamma*1{r_{t-1}<0}) r^2_{t-1}
           + beta sigma2_{t-1}.
Gaussian MLE by constrained optimisation over a reparameterisation
that enforces positivity; persistence alpha + gamma/2 + beta.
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

    def gjrgarch(it, a):
        if not a:
            err("gjrgarch یک ورودی می‌خواهد: [params, loglik, info] "
                "= gjrgarch(r)")
        if text_of(a[0]) is not None:
            err("gjrgarch: r بردار بازده عددی است، نه رشته")
        arr = as_array(a[0])
        if not isinstance(arr, np.ndarray) or arr.ndim != 2 \
                or arr.size == 0 or min(arr.shape) != 1:
            err("gjrgarch: r بردار ناتهی است")
        if np.iscomplexobj(arr):
            if np.any(arr.imag != 0):
                err("gjrgarch: r باید حقیقی باشد")
            arr = arr.real
        r = arr.ravel().astype(float)
        if not np.all(np.isfinite(r)):
            err("gjrgarch: بازده‌ها باید متناهی باشند")
        n = len(r)
        if n < 50:
            err("gjrgarch: دست‌کم 50 مشاهده لازم است")
        if r.std() == 0:
            err("gjrgarch: سری ثابت است؛ نوسانی نیست")
        opts = name_value("gjrgarch", list(a[1:]),
                          ["Horizon", "Mean"])
        horizon = 10
        if "Horizon" in opts:
            try:
                hv = float(scalar(opts["Horizon"]))
            except EvalError:
                err("gjrgarch: Horizon عدد صحیح مثبت است")
            if hv != int(hv) or hv < 1:
                err("gjrgarch: Horizon عدد صحیح مثبت است")
            horizon = int(hv)
        mean = float(r.mean())
        if "Mean" in opts:
            try:
                mean = float(scalar(opts["Mean"]))
            except EvalError:
                err("gjrgarch: Mean عدد اسکالر است")
            if not np.isfinite(mean):
                err("gjrgarch: Mean باید متناهی باشد")
        e = r - mean
        var0 = float(e.var())

        def unpack(theta):
            # omega > 0; alpha, gamma, beta >= 0 via softplus-ish
            # squares are avoided: use exp for omega and logistic
            # shares so persistence can approach but the search
            # stays finite.  theta = (log omega, a, g, b) raw.
            def logistic(v):
                if v >= 0:
                    return 1.0 / (1.0 + math.exp(-v))
                ev = math.exp(v)
                return ev / (1.0 + ev)
            omega = math.exp(min(max(theta[0], -50.0), 50.0))
            alpha = logistic(theta[1])
            gamma = 2.0 * logistic(theta[2])
            beta = logistic(theta[3])
            return omega, alpha, gamma, beta

        from scipy.signal import lfilter
        neg = (e < 0).astype(float)

        def variances(params):
            # s2[t] = u[t] + beta*s2[t-1] is a linear filter.
            omega, alpha, gamma, beta = params
            u = np.empty(n)
            u[0] = var0
            u[1:] = omega + (alpha + gamma * neg[:-1]) * e[:-1] ** 2
            return lfilter([1.0], [1.0, -beta], u)

        def nll(theta):
            params = unpack(theta)
            omega, alpha, gamma, beta = params
            if alpha + gamma / 2 + beta >= 1.5:
                return 1e10 + 1e6 * (alpha + gamma / 2 + beta)
            s2 = variances(params)
            if np.any(s2 <= 0) or not np.all(np.isfinite(s2)):
                return 1e100
            return float(0.5 * np.sum(np.log(2 * math.pi)
                                      + np.log(s2) + e ** 2 / s2))

        from scipy.optimize import minimize
        starts = []
        for alpha0, gamma0, beta0 in ((0.05, 0.1, 0.85),
                                      (0.1, 0.0, 0.8),
                                      (0.03, 0.2, 0.9),
                                      (0.15, 0.05, 0.7)):
            persist = alpha0 + gamma0 / 2 + beta0
            omega0 = max(var0 * (1 - persist), var0 * 1e-4)
            starts.append([math.log(omega0),
                           math.log(alpha0 / (1 - alpha0)),
                           math.log(gamma0 / (2 - gamma0))
                           if gamma0 > 0 else -4.0,
                           math.log(beta0 / (1 - beta0))])
        best = None
        for s in starts:
            res = minimize(nll, np.array(s), method="Nelder-Mead",
                           options={"maxiter": 4000, "xatol": 1e-9,
                                    "fatol": 1e-9})
            if best is None or res.fun < best.fun:
                best = res
        omega, alpha, gamma, beta = unpack(best.x)
        params = np.array([omega, alpha, gamma, beta])
        ll = -float(best.fun)
        s2 = variances(params)
        sigma = np.sqrt(s2)
        persist = alpha + gamma / 2 + beta
        uncond = omega / (1 - persist) if persist < 1 else np.inf
        # h-step variance forecast: E[s2_{n+h}] recursion with
        # E[shock * e^2] = (alpha + gamma/2) * E[s2].
        fc = np.empty(horizon)
        last_shock = alpha + (gamma if e[-1] < 0 else 0.0)
        fc[0] = omega + last_shock * e[-1] ** 2 + beta * s2[-1]
        for h in range(1, horizon):
            fc[h] = omega + persist * fc[h - 1]
        # Numerical Hessian SEs on the raw parameter scale.
        def nll_params(pv):
            if pv[0] <= 0 or np.any(pv[1:] < 0):
                return 1e100
            s2v = variances(tuple(pv))
            return float(0.5 * np.sum(np.log(2 * math.pi)
                                      + np.log(s2v)
                                      + e ** 2 / s2v))
        steps = np.maximum(np.abs(params) * 1e-5, 1e-7)
        hess = np.zeros((4, 4))
        f0 = nll_params(params)
        for i in range(4):
            ei = np.zeros(4)
            ei[i] = steps[i]
            hess[i, i] = (nll_params(params + ei) - 2 * f0
                          + nll_params(params - ei)) / steps[i] ** 2
            for j in range(i + 1, 4):
                ej = np.zeros(4)
                ej[j] = steps[j]
                hess[i, j] = hess[j, i] = (
                    nll_params(params + ei + ej)
                    - nll_params(params + ei - ej)
                    - nll_params(params - ei + ej)
                    + nll_params(params - ei - ej)) \
                    / (4 * steps[i] * steps[j])
        try:
            se = np.sqrt(np.maximum(
                np.diag(np.linalg.inv(hess)), 0.0))
        except np.linalg.LinAlgError:
            se = np.full(4, np.nan)
        info = StructArray(
            ["sigma", "stdResiduals", "persistence",
             "unconditionalVar", "forecastVar", "forecastSigma",
             "se", "mean", "aic", "bic", "n"],
            [[{
                "sigma": sigma.reshape(-1, 1),
                "stdResiduals": (e / sigma).reshape(-1, 1),
                "persistence": num(persist),
                "unconditionalVar": num(uncond),
                "forecastVar": fc.reshape(-1, 1),
                "forecastSigma": np.sqrt(fc).reshape(-1, 1),
                "se": se.reshape(1, -1),
                "mean": num(mean),
                "aic": num(-2 * ll + 2 * 4),
                "bic": num(-2 * ll + 4 * math.log(n)),
                "n": num(n),
            }]])
        return multi_out(it, [params.reshape(1, -1), num(ll), info])

    return {"gjrgarch": (
        gjrgarch,
        "[params, loglik, info] = gjrgarch(r, 'Horizon', h)\n"
        "برآورد درست‌نمایی بیشینهٔ GJR-GARCH(1,1) با اثر اهرمی: "
        "params برابر [omega alpha gamma beta] است و شوک منفی "
        "واریانس دورهٔ بعد را با ضریب alpha+gamma و شوک مثبت با "
        "alpha بالا می‌برد. info دارای sigma شرطی هر دوره، "
        "persistence برابر alpha+gamma/2+beta، واریانس نامشروط و "
        "پیش‌بینی واریانس تا افق h است. میانگین نمونه کم می‌شود "
        "مگر 'Mean' داده شود.\n"
        "مثال: [params, loglik, info] = gjrgarch("
        "0.01*sin((1:200)') + 0.005*cos((1:200)'*3))",
        (-1, 3), "آمار و احتمال")}
