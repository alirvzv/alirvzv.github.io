"""Phase 422: dcc - dynamic conditional correlation (Engle 2002).

Two-step estimation on a T-by-k return matrix: GARCH(1,1) for
each series, then DCC(1,1) on the standardised residuals u_t,
  Q_t = (1-a-b)*Qbar + a*u_{t-1}u_{t-1}' + b*Q_{t-1},
  R_t = diag(Q_t)^(-1/2) Q_t diag(Q_t)^(-1/2).
The Q recursion is a linear filter in each element, evaluated
with scipy.signal.lfilter; determinants and solves are batched.
Correlation forecasts iterate E[Q] toward Qbar.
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

    def garch11(e):
        from scipy.optimize import minimize
        from scipy.signal import lfilter
        n = len(e)
        var0 = float(e.var())

        def unpack(theta):
            omega = math.exp(min(max(theta[0], -30.0), 10.0))
            total = 0.999 * logistic(theta[1])
            share = logistic(theta[2])
            return omega, total * share, total * (1 - share)

        def variances(params):
            omega, alpha, beta = params
            u = np.empty(n)
            u[0] = var0
            u[1:] = omega + alpha * e[:-1] ** 2
            return lfilter([1.0], [1.0, -beta], u)

        def nll(theta):
            s2 = variances(unpack(theta))
            if np.any(s2 <= 0) or not np.all(np.isfinite(s2)):
                return 1e100
            return float(0.5 * np.sum(math.log(2 * math.pi)
                                      + np.log(s2) + e ** 2 / s2))

        best = None
        for alpha0, beta0 in ((0.08, 0.88), (0.15, 0.8),
                              (0.04, 0.93)):
            total = alpha0 + beta0
            omega0 = max(var0 * (1 - total), var0 * 1e-4)
            start = [math.log(omega0),
                     math.log(total / (0.999 - total)),
                     math.log(alpha0 / beta0)]
            res = minimize(nll, np.array(start), method="Nelder-Mead",
                           options={"maxiter": 3000, "xatol": 1e-10,
                                    "fatol": 1e-10})
            if best is None or res.fun < best.fun:
                best = res
        params = unpack(best.x)
        return params, np.sqrt(variances(params)), -float(best.fun)

    def dcc(it, a):
        if not a:
            err("dcc یک ورودی می‌خواهد: [params, loglik, info] "
                "= dcc(R)")
        if text_of(a[0]) is not None:
            err("dcc: R ماتریس بازده T در k است، نه رشته")
        arr = as_array(a[0])
        if not isinstance(arr, np.ndarray) or arr.ndim != 2 \
                or arr.size == 0:
            err("dcc: R ماتریس بازده T در k است")
        if np.iscomplexobj(arr):
            if np.any(arr.imag != 0):
                err("dcc: R باید حقیقی باشد")
            arr = arr.real
        R = arr.astype(float)
        if not np.all(np.isfinite(R)):
            err("dcc: بازده‌ها باید متناهی باشند")
        T, k = R.shape
        if k < 2:
            err("dcc: دست‌کم دو سری بازده لازم است (ستون‌های R)")
        if T < 100:
            err("dcc: دست‌کم 100 مشاهده لازم است")
        if np.any(R.std(axis=0) == 0):
            err("dcc: ستون ثابت در R هست")
        opts = name_value("dcc", list(a[1:]), ["Horizon"])
        horizon = 10
        if "Horizon" in opts:
            try:
                hv = float(scalar(opts["Horizon"]))
            except EvalError:
                err("dcc: Horizon عدد صحیح مثبت است")
            if hv != int(hv) or hv < 1:
                err("dcc: Horizon عدد صحیح مثبت است")
            horizon = int(hv)
        means = R.mean(axis=0)
        E = R - means
        gparams = np.empty((k, 3))
        sigma = np.empty((T, k))
        ll_uni = 0.0
        for j in range(k):
            params, sig, ll = garch11(E[:, j])
            gparams[j] = params
            sigma[:, j] = sig
            ll_uni += ll
        U = E / sigma
        Qbar = (U.T @ U) / T
        # Force a correlation-like target: unit diagonal scaling
        # is absorbed by R_t normalisation, keep Qbar as is.
        from scipy.optimize import minimize
        from scipy.signal import lfilter
        outer = U[:, :, None] * U[:, None, :]

        def q_path(a_, b_):
            C = (1 - a_ - b_) * Qbar[None, :, :] + a_ * outer
            C[0] = Qbar
            # Shift: Q_t uses u_{t-1}; rebuild C accordingly.
            C[1:] = (1 - a_ - b_) * Qbar + a_ * outer[:-1]
            return lfilter([1.0], [1.0, -b_], C, axis=0)

        def corr_of(Q):
            d = np.sqrt(np.diagonal(Q, axis1=1, axis2=2))
            return Q / (d[:, :, None] * d[:, None, :])

        def nll(theta):
            total = 0.999 * logistic(theta[0])
            share = logistic(theta[1])
            a_, b_ = total * share, total * (1 - share)
            Rc = corr_of(q_path(a_, b_))
            sign, logdet = np.linalg.slogdet(Rc)
            if np.any(sign <= 0):
                return 1e100
            sol = np.linalg.solve(Rc, U[:, :, None])[:, :, 0]
            quad = np.sum(U * sol, axis=1)
            val = 0.5 * float(np.sum(logdet + quad
                                     - np.sum(U ** 2, axis=1)))
            return val if np.isfinite(val) else 1e100

        best = None
        for a0, b0 in ((0.04, 0.92), (0.08, 0.85), (0.02, 0.96),
                       (0.12, 0.75)):
            total = a0 + b0
            start = [math.log(total / (0.999 - total)),
                     math.log(a0 / b0)]
            res = minimize(nll, np.array(start), method="Nelder-Mead",
                           options={"maxiter": 2000, "xatol": 1e-10,
                                    "fatol": 1e-10})
            if best is None or res.fun < best.fun:
                best = res
        total = 0.999 * logistic(best.x[0])
        share = logistic(best.x[1])
        a_hat, b_hat = total * share, total * (1 - share)
        Q = q_path(a_hat, b_hat)
        Rc = corr_of(Q)
        ll = ll_uni - float(best.fun)
        # Correlation forecast: first step exact, then E[Q] decay.
        fc_Q = np.empty((horizon, k, k))
        fc_Q[0] = ((1 - a_hat - b_hat) * Qbar
                   + a_hat * np.outer(U[-1], U[-1])
                   + b_hat * Q[-1])
        for h in range(1, horizon):
            fc_Q[h] = ((1 - a_hat - b_hat) * Qbar
                       + (a_hat + b_hat) * fc_Q[h - 1])
        d = np.sqrt(np.diagonal(fc_Q, axis1=1, axis2=2))
        fc_corr = fc_Q / (d[:, :, None] * d[:, None, :])
        dbar = np.sqrt(np.diag(Qbar))
        uncond = Qbar / np.outer(dbar, dbar)
        info = StructArray(
            ["corr", "sigma", "garchParams", "stdResiduals",
             "unconditionalCorr", "forecastCorr", "means", "n"],
            [[{"corr": Rc, "sigma": sigma, "garchParams": gparams,
               "stdResiduals": U, "unconditionalCorr": uncond,
               "forecastCorr": fc_corr,
               "means": means.reshape(1, -1), "n": num(T)}]])
        return multi_out(it, [np.array([[a_hat, b_hat]]), num(ll),
                              info])

    return {"dcc": (
        dcc,
        "[params, loglik, info] = dcc(R, 'Horizon', h)\n"
        "همبستگی شرطی پویای انگل (DCC-GARCH) برای ماتریس بازده "
        "T در k: نخست GARCH(1,1) هر سری، سپس params برابر [a b] "
        "در بازگشت Q با ماندگاری a+b. info شامل مسیر همبستگی "
        "corr (T در k در k)، نوسان‌های تک‌سری sigma، پارامترهای "
        "GARCH هر سری، همبستگی نامشروط و پیش‌بینی همبستگی تا افق "
        "h است؛ میانگین هر ستون کم می‌شود.\n"
        "مثال: t = (1:300)'; [params, loglik, info] = dcc("
        "[0.01*sin(t) 0.01*sin(t + 0.5) + 0.004*cos(3*t)])",
        (-1, 3), "مالی و اقتصادسنجی")}
