"""Phase 423: statespace - structural state-space estimation.

Models (Gaussian, estimated by diffuse maximum likelihood with
the Kalman filter; smoothed states by Rauch-Tung-Striebel):
  'locallevel'  y_t = mu_t + e_t,  mu_t = mu_{t-1} + w_t
  'localtrend'  adds a stochastic slope beta_t
  'ar1'         y_t = c + x_t + e_t, x_t = phi*x_{t-1} + w_t
Nonstationary states get a diffuse initial covariance and the
first d prediction-error terms (d = diffuse dimension) are
dropped from the likelihood, the standard de Jong concentrated
diffuse likelihood.  Forecasts iterate the transition with
covariance propagation.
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

    def kalman(y, Tm, Z, Q, sig_e2, x0, P0, diffuse_d):
        # Scalar (dim 1) and 2-state specialisations in plain
        # floats: numpy on 1x1/2x2 matrices is ~15x slower and
        # the optimiser needs hundreds of filter passes.
        n = len(y)
        dim = len(x0)
        xf = np.empty((n, dim))
        Pf = np.empty((n, dim, dim))
        innov = np.empty(n)
        F = np.empty(n)
        ll = 0.0
        if dim == 1:
            a = float(Tm[0, 0])
            q = float(Q[0, 0])
            x = float(x0[0])
            P = float(P0[0, 0])
            for t in range(n):
                v = y[t] - x
                Ft = P + sig_e2
                K = P / Ft
                x_f = x + K * v
                P_f = P - K * P
                xf[t, 0] = x_f
                Pf[t, 0, 0] = P_f
                innov[t] = v
                F[t] = Ft
                if t >= diffuse_d:
                    ll += -0.5 * (math.log(2 * math.pi * Ft)
                                  + v * v / Ft)
                x = a * x_f
                P = a * a * P_f + q
            xs = np.empty((n, 1))
            Ps = np.empty((n, 1, 1))
            xs[-1, 0] = xf[-1, 0]
            Ps[-1, 0, 0] = Pf[-1, 0, 0]
            for t in range(n - 2, -1, -1):
                Pp = a * a * Pf[t, 0, 0] + q
                J = Pf[t, 0, 0] * a / Pp if Pp > 0 else 0.0
                xs[t, 0] = xf[t, 0] + J * (xs[t + 1, 0]
                                            - a * xf[t, 0])
                Ps[t, 0, 0] = Pf[t, 0, 0] + J * J * (
                    Ps[t + 1, 0, 0] - Pp)
            return {"ll": ll, "xf": xf, "Pf": Pf, "xs": xs,
                    "Ps": Ps, "innov": innov, "F": F,
                    "x_next": np.array([x]),
                    "P_next": np.array([[P]])}
        # dim == 2: local linear trend, Z = [1, 0], Q diagonal.
        q0, q1 = float(Q[0, 0]), float(Q[1, 1])
        x0v, x1v = float(x0[0]), float(x0[1])
        p00, p01, p11 = float(P0[0, 0]), float(P0[0, 1]), \
            float(P0[1, 1])
        for t in range(n):
            v = y[t] - x0v
            Ft = p00 + sig_e2
            k0, k1 = p00 / Ft, p01 / Ft
            f0, f1 = x0v + k0 * v, x1v + k1 * v
            g00 = p00 - k0 * p00
            g01 = p01 - k0 * p01
            g11 = p11 - k1 * p01
            xf[t] = (f0, f1)
            Pf[t] = ((g00, g01), (g01, g11))
            innov[t] = v
            F[t] = Ft
            if t >= diffuse_d:
                ll += -0.5 * (math.log(2 * math.pi * Ft)
                              + v * v / Ft)
            x0v, x1v = f0 + f1, f1
            p00 = g00 + 2 * g01 + g11 + q0
            p01 = g01 + g11
            p11 = g11 + q1
        xs = np.empty((n, 2))
        Ps = np.empty((n, 2, 2))
        xs[-1] = xf[-1]
        Ps[-1] = Pf[-1]
        for t in range(n - 2, -1, -1):
            Pp = Tm @ Pf[t] @ Tm.T + Q
            J = Pf[t] @ Tm.T @ np.linalg.pinv(Pp)
            xs[t] = xf[t] + J @ (xs[t + 1] - Tm @ xf[t])
            Ps[t] = Pf[t] + J @ (Ps[t + 1] - Pp) @ J.T
        return {"ll": ll, "xf": xf, "Pf": Pf, "xs": xs, "Ps": Ps,
                "innov": innov, "F": F,
                "x_next": np.array([x0v, x1v]),
                "P_next": np.array([[p00, p01], [p01, p11]])}

    def statespace(it, a):
        if not a:
            err("statespace یک ورودی می‌خواهد: model = "
                "statespace(y, 'Model', 'locallevel')")
        if text_of(a[0]) is not None:
            err("statespace: y بردار عددی است، نه رشته")
        arr = as_array(a[0])
        if not isinstance(arr, np.ndarray) or arr.ndim != 2 \
                or arr.size == 0 or min(arr.shape) != 1:
            err("statespace: y بردار ناتهی است")
        if np.iscomplexobj(arr):
            if np.any(arr.imag != 0):
                err("statespace: y باید حقیقی باشد")
            arr = arr.real
        y = arr.ravel().astype(float)
        if not np.all(np.isfinite(y)):
            err("statespace: y باید متناهی باشد")
        n = len(y)
        if n < 20:
            err("statespace: دست‌کم 20 مشاهده لازم است")
        if y.std() == 0:
            err("statespace: سری ثابت است")
        opts = name_value("statespace", list(a[1:]),
                          ["Model", "Horizon"])
        model = "locallevel"
        if "Model" in opts:
            mv = text_of(opts["Model"])
            if mv is None or mv.strip().lower() not in (
                    "locallevel", "localtrend", "ar1"):
                err("statespace: Model یکی از 'locallevel' و "
                    "'localtrend' و 'ar1' است")
            model = mv.strip().lower()
        horizon = 10
        if "Horizon" in opts:
            try:
                hv = float(scalar(opts["Horizon"]))
            except EvalError:
                err("statespace: Horizon عدد صحیح مثبت است")
            if hv != int(hv) or hv < 1:
                err("statespace: Horizon عدد صحیح مثبت است")
            horizon = int(hv)
        vy = float(y.var())
        from scipy.optimize import minimize

        def build(theta):
            # theta: log variance ratios (+ atanh phi / mean for ar1)
            if model == "locallevel":
                sig_e2 = vy * math.exp(theta[0])
                sig_w2 = vy * math.exp(theta[1])
                Tm = np.array([[1.0]])
                Z = np.array([1.0])
                Q = np.array([[sig_w2]])
                x0 = np.array([y[0]])
                P0 = np.array([[1e7 * vy]])
                return Tm, Z, Q, sig_e2, x0, P0, 1, \
                    [math.sqrt(sig_e2), math.sqrt(sig_w2)], np.nan, 0.0
            if model == "localtrend":
                sig_e2 = vy * math.exp(theta[0])
                sig_l2 = vy * math.exp(theta[1])
                sig_s2 = vy * math.exp(theta[2])
                Tm = np.array([[1.0, 1.0], [0.0, 1.0]])
                Z = np.array([1.0, 0.0])
                Q = np.diag([sig_l2, sig_s2])
                x0 = np.array([y[0], 0.0])
                P0 = np.diag([1e7 * vy, 1e7 * vy])
                return Tm, Z, Q, sig_e2, x0, P0, 2, \
                    [math.sqrt(sig_e2), math.sqrt(sig_l2),
                     math.sqrt(sig_s2)], np.nan, 0.0
            sig_e2 = vy * math.exp(theta[0])
            sig_w2 = vy * math.exp(theta[1])
            phi = 0.999 * math.tanh(theta[2])
            c = theta[3]
            Tm = np.array([[phi]])
            Z = np.array([1.0])
            Q = np.array([[sig_w2]])
            x0 = np.array([0.0])
            P0 = np.array([[sig_w2 / max(1 - phi * phi, 1e-9)]])
            return Tm, Z, Q, sig_e2, x0, P0, 0, \
                [math.sqrt(sig_e2), math.sqrt(sig_w2)], phi, c

        def nll(theta):
            Tm, Z, Q, sig_e2, x0, P0, d, *_ = build(theta)
            yy = y - build(theta)[-1] if model == "ar1" else y
            out = kalman(yy, Tm, Z, Q, sig_e2, x0, P0, d)
            return -out["ll"] if np.isfinite(out["ll"]) else 1e100

        if model == "locallevel":
            starts = [[-1.0, -3.0], [-0.5, -1.0], [-2.0, -6.0]]
            bounds = [(-20, 5)] * 2
        elif model == "localtrend":
            starts = [[-1.0, -3.0, -8.0], [-0.5, -2.0, -5.0],
                      [-2.0, -5.0, -10.0]]
            bounds = [(-20, 5)] * 3
        else:
            starts = [[-1.0, -1.0, 1.0, float(y.mean())],
                      [-2.0, -0.5, 0.3, float(y.mean())]]
            bounds = [(-20, 5), (-20, 5), (-4, 4),
                      (float(y.min() - 10 * y.std()),
                       float(y.max() + 10 * y.std()))]
        best = None
        for s in starts:
            res = minimize(nll, np.array(s, dtype=float),
                           method="L-BFGS-B", bounds=bounds,
                           options={"maxiter": 60,
                                    "ftol": 1e-10})
            if best is None or res.fun < best.fun:
                best = res
        Tm, Z, Q, sig_e2, x0, P0, d, sigmas, phi, c = build(best.x)
        yy = y - c if model == "ar1" else y
        out = kalman(yy, Tm, Z, Q, sig_e2, x0, P0, d)
        ll = out["ll"]
        kpar = len(best.x)
        # Forecast from the one-step-ahead state.
        x = out["x_next"].copy()
        P = out["P_next"].copy()
        fc = np.empty(horizon)
        fc_se = np.empty(horizon)
        for h in range(horizon):
            fc[h] = Z @ x + c
            fc_se[h] = math.sqrt(max(float(Z @ P @ Z + sig_e2), 0.0))
            x = Tm @ x
            P = Tm @ P @ Tm.T + Q
        state_se = np.sqrt(np.maximum(
            np.diagonal(out["Ps"], axis1=1, axis2=2), 0.0))
        model_s = StructArray(
            ["Model", "SigmaObs", "SigmaState", "Phi", "Constant",
             "Filtered", "Smoothed", "StateSE", "Innovations",
             "InnovVar", "LogLikelihood", "AIC", "BIC",
             "Forecast", "ForecastSE", "NObs"],
            [[{"Model": model, "SigmaObs": num(sigmas[0]),
               "SigmaState": np.array([sigmas[1:]]),
               "Phi": num(phi), "Constant": num(c),
               "Filtered": out["xf"], "Smoothed": out["xs"],
               "StateSE": state_se,
               "Innovations": out["innov"].reshape(-1, 1),
               "InnovVar": out["F"].reshape(-1, 1),
               "LogLikelihood": num(ll),
               "AIC": num(-2 * ll + 2 * kpar),
               "BIC": num(-2 * ll + kpar * math.log(n)),
               "Forecast": fc.reshape(-1, 1),
               "ForecastSE": fc_se.reshape(-1, 1),
               "NObs": num(n)}]])
        return multi_out(it, [model_s])

    return {"statespace": (
        statespace,
        "model = statespace(y, 'Model', 'localtrend', 'Horizon', h)\n"
        "برآورد درست‌نمایی بیشینهٔ مدل فضای حالت ساختاری با فیلتر "
        "کالمن پخشی (diffuse) و هموارساز RTS: 'locallevel' سطح "
        "تصادفی، 'localtrend' سطح و شیب تصادفی و 'ar1' مؤلفهٔ "
        "AR(1) با ثابت و نویز مشاهده. ساختار model شامل "
        "SigmaObs و SigmaState و حالت‌های پالوده و هموارشده با "
        "خطای معیار و نوآوری‌ها و LogLikelihood و پیش‌بینی h "
        "گامی با ForecastSE است.\n"
        "مثال: model = statespace(cumsum(sin((1:120)')) + "
        "sin(3*(1:120)'), 'Model', 'locallevel')",
        (-1, 1), "مالی و اقتصادسنجی")}
