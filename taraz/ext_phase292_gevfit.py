"""Phase 292: gevfit - generalized extreme value MLE.

Replacement topic: the requested name 'fitdist' already exists in
mr.BUILTINS.  Maximum likelihood for the GEV (shape k, scale sigma,
location mu; MATLAB parameter order) by Nelder-Mead from
probability-weighted-moment starting values, standard errors from the
numerical observed information, and return levels for requested
return periods.  k > 0 is Frechet (heavy tail), k = 0 Gumbel,
k < 0 Weibull-type with a finite upper endpoint.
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

    def gevfit(it, a):
        if not a:
            err("gevfit یک ورودی می‌خواهد: [params, loglik, stats] "
                "= gevfit(x)")
        if text_of(a[0]) is not None:
            err("gevfit: x بردار عددی است، نه رشته")
        arr = as_array(a[0])
        if not isinstance(arr, np.ndarray) or arr.ndim != 2 \
                or arr.size == 0 or min(arr.shape) != 1:
            err("gevfit: x بردار ناتهی است")
        if np.iscomplexobj(arr):
            if np.any(arr.imag != 0):
                err("gevfit: x باید حقیقی باشد")
            arr = arr.real
        x = arr.ravel().astype(float)
        if not np.all(np.isfinite(x)):
            err("gevfit: x باید متناهی باشد (NaN و Inf نه)")
        n = len(x)
        if n < 10:
            err("gevfit: دست‌کم 10 مشاهده لازم است")
        if x.std() == 0:
            err("gevfit: نمونه ثابت است؛ برازش معنا ندارد")
        opts = name_value("gevfit", list(a[1:]),
                          ["ReturnPeriods", "Alpha"])
        periods = np.array([10.0, 50.0, 100.0])
        if "ReturnPeriods" in opts:
            pv = as_array(opts["ReturnPeriods"])
            if text_of(opts["ReturnPeriods"]) is not None \
                    or not isinstance(pv, np.ndarray) \
                    or min(pv.shape) != 1 or pv.size == 0:
                err("gevfit: ReturnPeriods بردار دوره‌های بازگشت است")
            periods = pv.ravel().astype(float)
            if not np.all(np.isfinite(periods)) \
                    or np.any(periods <= 1):
                err("gevfit: دورهٔ بازگشت بزرگ‌تر از 1 است")
        alpha = 0.05
        if "Alpha" in opts:
            try:
                alpha = float(scalar(opts["Alpha"]))
            except EvalError:
                err("gevfit: Alpha عددی میان 0 و 1 است")
            if not 0 < alpha < 1:
                err("gevfit: Alpha میان 0 و 1 است")
        from scipy.special import ndtri
        zcrit = float(ndtri(1 - alpha / 2))

        def nll(theta):
            k, log_sigma, mu = theta
            sigma = math.exp(log_sigma)
            z = (x - mu) / sigma
            if abs(k) < 1e-10:
                return float(n * log_sigma + np.sum(z)
                             + np.sum(np.exp(-z)))
            t = 1.0 + k * z
            if np.any(t <= 0):
                return 1e100
            return float(n * log_sigma
                         + (1.0 + 1.0 / k) * np.sum(np.log(t))
                         + np.sum(t ** (-1.0 / k)))

        # PWM (L-moment) starting values, Hosking's approximation.
        xs = np.sort(x)
        i = np.arange(1, n + 1)
        b0 = xs.mean()
        b1 = np.sum((i - 1) / (n - 1) * xs) / n
        b2 = np.sum((i - 1) * (i - 2) / ((n - 1) * (n - 2)) * xs) / n
        l1, l2 = b0, 2 * b1 - b0
        l3 = 6 * b2 - 6 * b1 + b0
        tau3 = l3 / l2 if l2 != 0 else 0.0
        c = 2.0 / (3.0 + tau3) - math.log(2) / math.log(3) \
            if abs(3.0 + tau3) > 1e-9 else 0.0
        k0 = 7.8590 * c + 2.9554 * c * c  # Hosking shape (=-k here)
        k0 = -k0
        k0 = min(max(k0, -0.9), 0.9)
        if abs(k0) < 1e-6:
            sigma0 = l2 / math.log(2)
            mu0 = l1 - 0.5772156649 * sigma0
        else:
            from scipy.special import gamma as gamma_fn
            g = float(gamma_fn(1 + k0))
            sigma0 = l2 * k0 / ((1 - 2 ** (-k0)) * g)
            mu0 = l1 - sigma0 * (1 - g) / k0
        if not np.isfinite(sigma0) or sigma0 <= 0:
            sigma0 = x.std()
            mu0 = x.mean()
            k0 = 0.0

        from scipy.optimize import minimize
        best = None
        for start in ([k0, math.log(sigma0), mu0],
                      [0.0, math.log(x.std()), x.mean()],
                      [0.2, math.log(x.std()), np.median(x)],
                      [-0.2, math.log(x.std()), np.median(x)]):
            res = minimize(nll, np.array(start, dtype=float),
                           method="Nelder-Mead",
                           options={"maxiter": 5000, "xatol": 1e-10,
                                    "fatol": 1e-10})
            if best is None or res.fun < best.fun:
                best = res
        k, log_sigma, mu = best.x
        sigma = math.exp(log_sigma)
        if k <= -1.0:
            err("gevfit: شکل برآوردی k<=-1 است؛ درست‌نمایی "
                "نامحدود و برآورد معتبر نیست")
        ll = -float(best.fun)

        # Observed information by central differences on
        # theta = (k, log sigma, mu); delta method for sigma.
        theta = best.x
        steps = np.array([1e-5, 1e-5, 1e-5 * max(1.0, abs(mu))])
        hess = np.zeros((3, 3))
        f0 = nll(theta)
        for i in range(3):
            ei = np.zeros(3)
            ei[i] = steps[i]
            hess[i, i] = (nll(theta + ei) - 2 * f0
                          + nll(theta - ei)) / steps[i] ** 2
            for j in range(i + 1, 3):
                ej = np.zeros(3)
                ej[j] = steps[j]
                hess[i, j] = hess[j, i] = (
                    nll(theta + ei + ej) - nll(theta + ei - ej)
                    - nll(theta - ei + ej)
                    + nll(theta - ei - ej)) / (4 * steps[i] * steps[j])
        try:
            cov = np.linalg.inv(hess)
            se_theta = np.sqrt(np.maximum(np.diag(cov), 0.0))
            se = np.array([se_theta[0], sigma * se_theta[1],
                           se_theta[2]])
        except np.linalg.LinAlgError:
            se = np.full(3, np.nan)
        params = np.array([k, sigma, mu])
        ci = np.c_[params - zcrit * se, params + zcrit * se]
        # Return levels: x_T = mu + sigma/k * ((-log(1-1/T))^-k - 1)
        y = -np.log(1.0 - 1.0 / periods)
        if abs(k) < 1e-10:
            levels = mu - sigma * np.log(y)
        else:
            levels = mu + sigma / k * (y ** (-k) - 1.0)
        endpoint = mu - sigma / k if k < 0 else np.inf
        stats = StructArray(
            ["se", "ci", "aic", "bic", "returnPeriods",
             "returnLevels", "upperEndpoint", "n"],
            [[{
                "se": se.reshape(1, -1), "ci": ci,
                "aic": num(-2 * ll + 2 * 3),
                "bic": num(-2 * ll + 3 * math.log(n)),
                "returnPeriods": periods.reshape(-1, 1),
                "returnLevels": levels.reshape(-1, 1),
                "upperEndpoint": num(endpoint),
                "n": num(n),
            }]])
        return multi_out(it, [params.reshape(1, -1), num(ll), stats])

    return {"gevfit": (
        gevfit,
        "[params, loglik, stats] = gevfit(x, 'ReturnPeriods', T)\n"
        "برازش درست‌نمایی بیشینهٔ توزیع مقدار حدی تعمیم‌یافته: "
        "params برابر [k sigma mu] است (k مثبت دم سنگین فرشه، صفر "
        "گامبل، منفی کران بالای متناهی). stats دارای se و ci و aic "
        "و bic و returnLevels (سطح بازگشت برای دوره‌های T، پیش‌فرض "
        "10 و 50 و 100) و upperEndpoint است.\n"
        "مثال: [params, loglik, stats] = gevfit([12; 15; 9; 20; 14; "
        "11; 18; 13; 16; 10; 22; 17])",
        (-1, 3), "آمار و احتمال")}
