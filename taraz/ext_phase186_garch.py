"""Phase 186: GARCH volatility model and variance forecast.

model = garch(y)            GARCH(1,1) by Gaussian maximum likelihood
model = garch(y, p, q)      p GARCH lags, q ARCH lags:
    sigma2(t) = omega + sum_i alpha(i) eps(t-i)^2
                      + sum_j beta(j)  sigma2(t-j),   eps = y - mean(y)
    Stationarity sum(alpha)+sum(beta) < 1 is enforced by reparameterising
    (softmax shares of a sigmoid total), omega > 0 by exponentiation.
    model fields: Mean, Constant (omega), ARCH, GARCH, P, Q,
    LogLikelihood, Variance (in-sample conditional variances),
    Residuals.
[vf, vbar] = garchforecast(model, h)
    h-step-ahead conditional variance forecast by the recursion above
    (future eps^2 replaced by its expectation, the forecast variance);
    vbar = omega/(1-sum(alpha)-sum(beta)) is the unconditional variance
    the forecast converges to.
"""


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]
    multi_out = H["multi_out"]
    StructArray = H["StructArray"]

    def mat(name, v):
        try:
            a = H["as_array"](v)
        except EvalError:
            raise EvalError(f"{name}: ورودی باید ماتریس عددی باشد")
        if not isinstance(a, np.ndarray) or a.ndim != 2 or a.size == 0:
            raise EvalError(f"{name}: ورودی باید ماتریس عددی ناتهی باشد")
        if np.iscomplexobj(a):
            raise EvalError(f"{name}: داده باید حقیقی باشد")
        a = a.astype(float)
        if not np.all(np.isfinite(a)):
            raise EvalError(f"{name}: دادهٔ گمشده یا نامتناهی پذیرفته نیست")
        return a

    def unpack(theta, p, q):
        omega = np.exp(theta[0])
        shares = np.exp(theta[1:1 + p + q] - np.max(theta[1:1 + p + q]))
        shares = shares / shares.sum()
        total = 0.999 / (1 + np.exp(-theta[-1]))
        coefs = total * shares
        return omega, coefs[:q], coefs[q:]     # alpha (ARCH), beta (GARCH)

    def variances(eps, omega, alpha, beta, v0):
        n = len(eps)
        var = np.empty(n)
        q, p = len(alpha), len(beta)
        e2 = eps ** 2
        for t in range(n):
            v = omega
            for i in range(q):
                v += alpha[i] * (e2[t - 1 - i] if t - 1 - i >= 0 else v0)
            for j in range(p):
                v += beta[j] * (var[t - 1 - j] if t - 1 - j >= 0 else v0)
            var[t] = v
        return var

    def garch(it, a):
        if not 1 <= len(a) <= 3:
            raise EvalError("garch یک تا سه ورودی می‌خواهد: "
                            "model = garch(y, p, q)")
        y = mat("garch", a[0])
        if min(y.shape) != 1:
            raise EvalError("garch: y سری زمانی برداری است")
        y = y.ravel()
        n = len(y)
        p = int(H["scalar"](a[1])) if len(a) >= 2 else 1
        q = int(H["scalar"](a[2])) if len(a) >= 3 else 1
        if p < 0 or q < 1 or p > 5 or q > 5:
            raise EvalError("garch: مرتبه‌ها p در 0..5 و q در 1..5 باشند")
        if n < 50:
            raise EvalError("garch: برای برآورد مطمئن دست‌کم 50 مشاهده لازم "
                            f"است (داده‌شده {n})")
        if np.std(y) == 0:
            raise EvalError("garch: سری ثابت نوسان ندارد")
        mu = float(y.mean())
        eps = y - mu
        v0 = float(np.var(eps))

        def nll(theta):
            omega, alpha, beta = unpack(theta, p, q)
            var = variances(eps, omega, alpha, beta, v0)
            if np.any(var <= 0) or not np.all(np.isfinite(var)):
                return 1e12
            return 0.5 * float(np.sum(np.log(2 * np.pi * var)
                                      + eps ** 2 / var))

        from scipy.optimize import minimize
        best = None
        # starts: persistent, moderate, and near-ARCH-only
        for total0, arch_share in ((0.95, 0.1), (0.8, 0.3), (0.5, 0.8)):
            shares = np.empty(p + q)
            shares[:q] = arch_share / q
            if p:
                shares[q:] = (1 - arch_share) / p
            theta0 = np.concatenate([
                [np.log(max(v0 * (1 - total0), 1e-8))],
                np.log(shares),
                [np.log(total0 / (0.999 - total0))]])
            sol = minimize(nll, theta0, method="Nelder-Mead",
                           options={"maxiter": 4000, "xatol": 1e-8,
                                    "fatol": 1e-10})
            if best is None or sol.fun < best.fun:
                best = sol
        omega, alpha, beta = unpack(best.x, p, q)
        var = variances(eps, omega, alpha, beta, v0)
        model = StructArray(
            ["Mean", "Constant", "ARCH", "GARCH", "P", "Q",
             "LogLikelihood", "Variance", "Residuals"],
            [[{"Mean": np.array([[mu]]),
               "Constant": np.array([[omega]]),
               "ARCH": alpha.reshape(1, -1),
               "GARCH": beta.reshape(1, -1) if p else np.empty((1, 0)),
               "P": np.array([[float(p)]]),
               "Q": np.array([[float(q)]]),
               "LogLikelihood": np.array([[-float(best.fun)]]),
               "Variance": var.reshape(-1, 1),
               "Residuals": eps.reshape(-1, 1)}]])
        return model

    def garchforecast(it, a):
        if len(a) != 2:
            raise EvalError("garchforecast دو ورودی می‌خواهد: "
                            "[vf, vbar] = garchforecast(model, h)")
        model = a[0]
        if not isinstance(model, StructArray) or model.size != 1:
            raise EvalError("garchforecast: ورودی نخست ساختار مدل garch است")
        f = model.data[0][0]
        need = {"Constant", "ARCH", "GARCH", "Variance", "Residuals"}
        if not need <= set(model.fields):
            raise EvalError("garchforecast: مدل فیلدهای Constant و ARCH و "
                            "GARCH و Variance و Residuals را می‌خواهد")
        h = H["scalar"](a[1])
        if h != int(h) or not 1 <= h <= 10000:
            raise EvalError("garchforecast: افق h عدد صحیح مثبت است")
        h = int(h)
        omega = float(mat("garchforecast", f["Constant"]).ravel()[0])
        alpha = mat("garchforecast", f["ARCH"]).ravel() \
            if np.asarray(f["ARCH"]).size else np.empty(0)
        beta = mat("garchforecast", f["GARCH"]).ravel() \
            if np.asarray(f["GARCH"]).size else np.empty(0)
        resid = mat("garchforecast", f["Residuals"]).ravel()
        var_hist = mat("garchforecast", f["Variance"]).ravel()
        if omega <= 0 or np.any(alpha < 0) or np.any(beta < 0):
            raise EvalError("garchforecast: ضرایب مدل باید نامنفی و "
                            "Constant مثبت باشد")
        total = alpha.sum() + beta.sum()
        if total >= 1:
            raise EvalError("garchforecast: مدل نامانا است "
                            "(مجموع ضرایب >= 1)؛ پیش‌بینی واگرا می‌شود")
        if len(resid) < len(alpha) or len(var_hist) < len(beta):
            raise EvalError("garchforecast: تاریخچهٔ مدل برای این مرتبه "
                            "کوتاه است")
        # extended series: index t is the last observed point
        e2 = list(resid ** 2)
        var = list(var_hist)
        vf = np.empty(h)
        for s in range(h):
            v = omega
            for i, al in enumerate(alpha):
                idx = len(e2) - 1 - i
                v += al * (e2[idx] if idx < len(resid) else var[idx])
            for j, be in enumerate(beta):
                v += be * var[len(var) - 1 - j]
            vf[s] = v
            e2.append(v)        # E[eps^2] = forecast variance
            var.append(v)
        vbar = omega / (1 - total)
        return multi_out(it, [vf.reshape(-1, 1), np.array([[vbar]])])

    cat = "آمار و احتمال"
    return {
        "garch": (garch,
                  "model = garch(y, p, q)\n"
                  "برآورد بیشینهٔ درست‌نمایی مدل GARCH(p,q): واریانس شرطی "
                  "omega + Σ alpha_i eps^2 + Σ beta_j sigma2 با قید مانایی؛ "
                  "p و q پیش‌فرض 1 اند. مدل ساختاری با فیلدهای Mean و "
                  "Constant و ARCH و GARCH و LogLikelihood و Variance و "
                  "Residuals است.\n"
                  "مثال: model = garch(0.01*sin((1:200)') + 0.02*cos(7*(1:200)'))",
                  (3, 1), cat),
        "garchforecast": (garchforecast,
                          "[vf, vbar] = garchforecast(model, h)\n"
                          "پیش‌بینی واریانس شرطی h گام پیش‌رو از مدل garch؛ "
                          "vf بردار ستونی پیش‌بینی و vbar واریانس نامشروط "
                          "omega/(1-sum(alpha)-sum(beta)) است که پیش‌بینی "
                          "به آن همگرا می‌شود.\n"
                          "مثال: m = struct('Constant', 0.1, 'ARCH', 0.2, 'GARCH', 0.7, 'Residuals', [1; -1], 'Variance', [0.5; 0.4]); vf = garchforecast(m, 5)",
                          (2, 2), cat),
    }
