"""Phase 296: varmodel - vector autoregression VAR(p).

Replacement topic: the requested name 'arima' already exists in
mr.BUILTINS.  Equation-by-equation OLS (the exact MLE under Gaussian
innovations), residual covariance, companion-matrix stability,
Cholesky impulse responses, forecast-error variance decomposition,
and h-step forecasts with standard errors from the MA representation.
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

    def varmodel(it, a):
        if len(a) < 2:
            err("varmodel دو ورودی می‌خواهد: [coef, Sigma, info] = "
                "varmodel(Y, p)")
        if text_of(a[0]) is not None:
            err("varmodel: Y ماتریس عددی است، نه رشته")
        Y = as_array(a[0])
        if not isinstance(Y, np.ndarray) or Y.ndim != 2 \
                or Y.size == 0:
            err("varmodel: Y ماتریس دوبعدی ناتهی است "
                "(سطر زمان، ستون متغیر)")
        if np.iscomplexobj(Y):
            if np.any(Y.imag != 0):
                err("varmodel: Y باید حقیقی باشد")
            Y = Y.real
        Y = Y.astype(float)
        if not np.all(np.isfinite(Y)):
            err("varmodel: داده‌ها باید متناهی باشند (NaN و Inf نه)")
        T, k = Y.shape
        try:
            pf = float(scalar(a[1]))
        except EvalError:
            err("varmodel: p مرتبهٔ وقفه، عدد صحیح مثبت است")
        if pf != int(pf) or pf < 1:
            err("varmodel: p عدد صحیح مثبت است")
        p = int(pf)
        opts = name_value("varmodel", list(a[2:]),
                          ["Constant", "Horizon"])
        constant = True
        if "Constant" in opts:
            v = opts["Constant"]
            t = text_of(v)
            if t is not None:
                if t.strip().lower() in ("true", "on", "yes"):
                    constant = True
                elif t.strip().lower() in ("false", "off", "no"):
                    constant = False
                else:
                    err("varmodel: Constant درست/نادرست است")
            else:
                try:
                    constant = bool(scalar(v))
                except EvalError:
                    err("varmodel: Constant درست/نادرست است")
        horizon = 10
        if "Horizon" in opts:
            try:
                hv = float(scalar(opts["Horizon"]))
            except EvalError:
                err("varmodel: Horizon عدد صحیح مثبت است")
            if hv != int(hv) or hv < 1:
                err("varmodel: Horizon عدد صحیح مثبت است")
            horizon = int(hv)
        nreg = k * p + (1 if constant else 0)
        nobs = T - p
        if nobs <= nreg:
            err("varmodel: مشاهده برای برآورد کافی نیست؛ T را "
                "بیشتر یا p را کمتر کنید")
        # Design matrix: [1, Y_{t-1}, ..., Y_{t-p}].
        rows = []
        for t in range(p, T):
            row = [1.0] if constant else []
            for lag in range(1, p + 1):
                row.extend(Y[t - lag].tolist())
            rows.append(row)
        Xd = np.array(rows)
        Ydep = Y[p:]
        coef, *_ = np.linalg.lstsq(Xd, Ydep, rcond=None)
        resid = Ydep - Xd @ coef
        Sigma = resid.T @ resid / nobs  # MLE divisor
        Sigma_unb = resid.T @ resid / (nobs - nreg)
        sign, logdet = np.linalg.slogdet(Sigma)
        if sign <= 0:
            err("varmodel: کوواریانس باقیمانده‌ها تکین است؛ "
                "متغیرها هم‌خط‌اند")
        ll = -0.5 * nobs * (k * math.log(2 * math.pi) + logdet + k)
        npar = k * nreg + k * (k + 1) // 2
        # Coefficient blocks A_lag (k x k), intercept.
        intercept = coef[0] if constant else np.zeros(k)
        off = 1 if constant else 0
        A_blocks = np.zeros((k, k, p))
        for lag in range(p):
            A_blocks[:, :, lag] = \
                coef[off + lag * k: off + (lag + 1) * k].T
        # Companion matrix and stability.
        if p == 1:
            comp = A_blocks[:, :, 0]
        else:
            comp = np.zeros((k * p, k * p))
            comp[:k, :] = np.hstack(
                [A_blocks[:, :, lag] for lag in range(p)])
            comp[k:, :-k] = np.eye(k * (p - 1))
        roots = np.linalg.eigvals(comp)
        max_root = float(np.max(np.abs(roots))) if len(roots) else 0.0
        # MA coefficients Psi_j and Cholesky IRF.
        Psi = [np.eye(k)]
        for j in range(1, horizon):
            acc = np.zeros((k, k))
            for lag in range(1, min(j, p) + 1):
                acc += A_blocks[:, :, lag - 1] @ Psi[j - lag]
            Psi.append(acc)
        chol = np.linalg.cholesky(Sigma)
        irf = np.zeros((k, k, horizon))
        fevd = np.zeros((k, k, horizon))
        for h in range(horizon):
            irf[:, :, h] = Psi[h] @ chol
            num_f = np.sum(np.array(
                [irf[:, :, j] ** 2 for j in range(h + 1)]), axis=0)
            fevd[:, :, h] = 100.0 * num_f / num_f.sum(
                axis=1, keepdims=True)
        # Forecasts and their standard errors.
        hist = [Y[t].copy() for t in range(T)]
        forecast = np.zeros((horizon, k))
        for h in range(horizon):
            val = intercept.copy()
            for lag in range(1, p + 1):
                val += A_blocks[:, :, lag - 1] @ hist[-lag]
            forecast[h] = val
            hist.append(val)
        fc_var = np.zeros((horizon, k))
        acc = np.zeros((k, k))
        for h in range(horizon):
            acc = acc + Psi[h] @ Sigma @ Psi[h].T
            fc_var[h] = np.diag(acc)
        info = StructArray(
            ["A", "intercept", "residuals", "sigmaUnbiased",
             "loglik", "aic", "bic", "maxRoot", "stable", "irf",
             "fevd", "forecast", "forecastSE", "nObs"],
            [[{
                "A": A_blocks,
                "intercept": intercept.reshape(-1, 1),
                "residuals": resid,
                "sigmaUnbiased": Sigma_unb,
                "loglik": num(ll),
                "aic": num(-2 * ll + 2 * npar),
                "bic": num(-2 * ll + npar * math.log(nobs)),
                "maxRoot": num(max_root),
                "stable": num(1.0 if max_root < 1 else 0.0),
                "irf": irf, "fevd": fevd,
                "forecast": forecast,
                "forecastSE": np.sqrt(np.maximum(fc_var, 0.0)),
                "nObs": num(nobs),
            }]])
        return multi_out(it, [coef, Sigma, info])

    return {"varmodel": (
        varmodel,
        "[coef, Sigma, info] = varmodel(Y, p, 'Horizon', h)\n"
        "خودرگرسیون برداری VAR(p) با کمترین مربعات معادله‌به‌معادله: "
        "coef ضرایب روی [1, Y_{t-1}, ..., Y_{t-p}] و Sigma "
        "کوواریانس نوآوری است. info دارای A (بلوک‌های وقفه)، "
        "پایداری از ریشه‌های ماتریس همراه، irf چولسکی و fevd "
        "(تجزیهٔ واریانس خطای پیش‌بینی، درصد) تا افق h، و forecast "
        "با forecastSE است. 'Constant', false عرض از مبدأ را حذف "
        "می‌کند.\n"
        "مثال: [coef, Sigma, info] = varmodel([1 2; 1.2 1.8; 1.1 "
        "2.1; 1.3 1.9; 1.2 2.2; 1.4 2.0; 1.3 2.3; 1.5 2.1], 1)",
        (-1, 3), "آمار و احتمال")}
