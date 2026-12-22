"""Phase 424: structuralts - basic structural time-series model.

y_t = mu_t + gamma_t + e_t with stochastic level (and slope)
and a dummy seasonal component of period m whose effects sum to
zero over a cycle: gamma_t = -sum_{j=1}^{m-1} gamma_{t-j} + w_t.
Variance components (irregular, level, slope, seasonal) are
estimated by diffuse maximum likelihood through the Kalman
filter; components come from the RTS smoother.  'Trend' is
'linear' (level + slope, default), 'level', or 'none' (fixed
level); 'Seasonal', false drops the seasonal state.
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

    def structuralts(it, a):
        if not a:
            err("structuralts یک ورودی می‌خواهد: [comp, info] = "
                "structuralts(y, 'Period', 12)")
        if text_of(a[0]) is not None:
            err("structuralts: y بردار عددی است، نه رشته")
        arr = as_array(a[0])
        if not isinstance(arr, np.ndarray) or arr.ndim != 2 \
                or arr.size == 0 or min(arr.shape) != 1:
            err("structuralts: y بردار ناتهی است")
        if np.iscomplexobj(arr):
            if np.any(arr.imag != 0):
                err("structuralts: y باید حقیقی باشد")
            arr = arr.real
        y = arr.ravel().astype(float)
        if not np.all(np.isfinite(y)):
            err("structuralts: y باید متناهی باشد")
        n = len(y)
        opts = name_value("structuralts", list(a[1:]),
                          ["Period", "Trend", "Seasonal", "Horizon"])
        period = 12
        if "Period" in opts:
            try:
                pf = float(scalar(opts["Period"]))
            except EvalError:
                err("structuralts: Period عدد صحیح دست‌کم 2 است")
            if pf != int(pf) or pf < 2 or pf > 366:
                err("structuralts: Period عدد صحیح دست‌کم 2 است")
            period = int(pf)
        trend = "linear"
        if "Trend" in opts:
            tv = text_of(opts["Trend"])
            if tv is None or tv.strip().lower() not in (
                    "linear", "level", "none"):
                err("structuralts: Trend یکی از 'linear' و "
                    "'level' و 'none' است")
            trend = tv.strip().lower()
        seasonal = True
        if "Seasonal" in opts:
            sv = opts["Seasonal"]
            st = text_of(sv)
            if st is not None:
                if st.strip().lower() in ("true", "on", "yes"):
                    seasonal = True
                elif st.strip().lower() in ("false", "off", "no"):
                    seasonal = False
                else:
                    err("structuralts: Seasonal مقدار منطقی است")
            else:
                try:
                    seasonal = bool(float(scalar(sv)))
                except EvalError:
                    err("structuralts: Seasonal مقدار منطقی است")
        horizon = period
        if "Horizon" in opts:
            try:
                hv = float(scalar(opts["Horizon"]))
            except EvalError:
                err("structuralts: Horizon عدد صحیح مثبت است")
            if hv != int(hv) or hv < 1:
                err("structuralts: Horizon عدد صحیح مثبت است")
            horizon = int(hv)
        if seasonal and n < 2 * period:
            err("structuralts: برای مؤلفهٔ فصلی دست‌کم دو دورهٔ "
                "کامل لازم است")
        if n < 20:
            err("structuralts: دست‌کم 20 مشاهده لازم است")
        if y.std() == 0:
            err("structuralts: سری ثابت است")
        # State: [level, (slope), gamma_t .. gamma_{t-m+2}]
        ntrend = 2 if trend == "linear" else 1
        nseas = period - 1 if seasonal else 0
        dim = ntrend + nseas
        Tm = np.zeros((dim, dim))
        Tm[0, 0] = 1.0
        if trend == "linear":
            Tm[0, 1] = 1.0
            Tm[1, 1] = 1.0
        if seasonal:
            Tm[ntrend, ntrend:] = -1.0
            for i in range(nseas - 1):
                Tm[ntrend + 1 + i, ntrend + i] = 1.0
        Z = np.zeros(dim)
        Z[0] = 1.0
        if seasonal:
            Z[ntrend] = 1.0
        vy = float(y.var())
        # Variance parameters present, in order.
        names = ["irregular", "level"]
        if trend == "linear":
            names.append("slope")
        if seasonal:
            names.append("seasonal")

        def build(theta):
            var = {nm: vy * math.exp(theta[i])
                   for i, nm in enumerate(names)}
            if trend == "none":
                var["level"] = 0.0
            Q = np.zeros((dim, dim))
            Q[0, 0] = var["level"]
            if trend == "linear":
                Q[1, 1] = var["slope"]
            if seasonal:
                Q[ntrend, ntrend] = var["seasonal"]
            return Q, var["irregular"], var

        def trans_x(x):
            out = x.copy()
            if trend == "linear":
                out[0] = x[0] + x[1]
            if seasonal:
                out[ntrend] = -np.sum(x[ntrend:])
                out[ntrend + 1:] = x[ntrend:-1]
            return out

        def trans_P(P):
            # Tm @ P @ Tm.T via the sparse transition structure:
            # level row/col absorb the slope, the first seasonal
            # row/col is minus the sum of the seasonal block, the
            # rest shifts.  Much faster than dense matmuls at
            # dim ~ period + 2 inside the optimiser.
            A = P.copy()
            if trend == "linear":
                A[0] = P[0] + P[1]
            if seasonal:
                A[ntrend] = -np.sum(P[ntrend:], axis=0)
                A[ntrend + 1:] = P[ntrend:-1]
            B = A.copy()
            if trend == "linear":
                B[:, 0] = A[:, 0] + A[:, 1]
            if seasonal:
                B[:, ntrend] = -np.sum(A[:, ntrend:], axis=1)
                B[:, ntrend + 1:] = A[:, ntrend:-1]
            return B

        def kalman(Q, sig_e2, want_states=False):
            x = np.zeros(dim)
            x[0] = y[0]
            P = np.diag(np.full(dim, 1e7 * vy))
            xf = np.empty((n, dim)) if want_states else None
            Pf = np.empty((n, dim, dim)) if want_states else None
            ll = 0.0
            for t in range(n):
                zp = P[0] + P[ntrend] if seasonal else P[0]
                pred = x[0] + x[ntrend] if seasonal else x[0]
                v = y[t] - pred
                Ft = float(zp[0] + (zp[ntrend] if seasonal else 0.0)
                           + sig_e2)
                K = (P[:, 0] + P[:, ntrend]) / Ft if seasonal \
                    else P[:, 0] / Ft
                x_f = x + K * v
                P_f = P - np.outer(K, zp)
                if want_states:
                    xf[t] = x_f
                    Pf[t] = P_f
                if t >= dim:
                    ll += -0.5 * (math.log(2 * math.pi * Ft)
                                  + v * v / Ft)
                x = trans_x(x_f)
                P = trans_P(P_f) + Q
            if not want_states:
                return ll
            xs = np.empty((n, dim))
            xs[-1] = xf[-1]
            Ps = np.empty((n, dim, dim))
            Ps[-1] = Pf[-1]
            for t in range(n - 2, -1, -1):
                Pp = trans_P(Pf[t]) + Q
                J = np.linalg.solve(
                    Pp.T, (Pf[t] @ Tm.T).T).T
                xs[t] = xf[t] + J @ (xs[t + 1] - trans_x(xf[t]))
                Ps[t] = Pf[t] + J @ (Ps[t + 1] - Pp) @ J.T
            return ll, xs, Ps, x, P

        def nll(theta):
            Q, sig_e2, _ = build(theta)
            ll = kalman(Q, sig_e2)
            return -ll if np.isfinite(ll) else 1e100

        from scipy.optimize import minimize
        base = {"irregular": -1.0, "level": -4.0, "slope": -10.0,
                "seasonal": -6.0}
        starts = [[base[nm] for nm in names],
                  [base[nm] + 1.5 for nm in names]]
        best = None
        for s in starts:
            res = minimize(nll, np.array(s, dtype=float),
                           method="L-BFGS-B",
                           bounds=[(-24, 5)] * len(names),
                           options={"maxiter": 80})
            if best is None or res.fun < best.fun:
                best = res
        Q, sig_e2, var = build(best.x)
        ll, xs, Ps, x_next, P_next = kalman(Q, sig_e2, True)
        trend_c = xs[:, 0]
        slope_c = xs[:, 1] if trend == "linear" else np.zeros(n)
        seas_c = xs[:, ntrend] if seasonal else np.zeros(n)
        irregular = y - trend_c - seas_c
        # Seasonal pattern over one full cycle ending at t = n.
        if seasonal:
            pattern = np.empty(period)
            pattern[:period - 1] = xs[-1, ntrend:]
            pattern[period - 1] = -np.sum(pattern[:period - 1])
            # pattern[j] is the effect j steps before the end;
            # present in calendar order of the last cycle.
            pattern = pattern[::-1].copy()
        else:
            pattern = np.zeros(0)
        x = x_next.copy()
        P = P_next.copy()
        fc = np.empty(horizon)
        fc_se = np.empty(horizon)
        for h in range(horizon):
            fc[h] = Z @ x
            fc_se[h] = math.sqrt(max(float(Z @ P @ Z + sig_e2), 0.0))
            x = trans_x(x)
            P = trans_P(P) + Q
        sigmas = np.array([math.sqrt(var[nm]) for nm in names])
        comp = StructArray(
            ["trend", "slope", "seasonal", "irregular", "fitted"],
            [[{"trend": trend_c.reshape(-1, 1),
               "slope": slope_c.reshape(-1, 1),
               "seasonal": seas_c.reshape(-1, 1),
               "irregular": irregular.reshape(-1, 1),
               "fitted": (trend_c + seas_c).reshape(-1, 1)}]])
        info = StructArray(
            ["period", "trendModel", "sigmaNames", "sigmas",
             "seasonalPattern", "logLikelihood", "aic", "bic",
             "forecast", "forecastSE", "nobs"],
            [[{"period": num(period), "trendModel": trend,
               "sigmaNames": ",".join(names),
               "sigmas": sigmas.reshape(1, -1),
               "seasonalPattern": pattern.reshape(-1, 1),
               "logLikelihood": num(ll),
               "aic": num(-2 * ll + 2 * len(names)),
               "bic": num(-2 * ll + len(names) * math.log(n)),
               "forecast": fc.reshape(-1, 1),
               "forecastSE": fc_se.reshape(-1, 1),
               "nobs": num(n)}]])
        return multi_out(it, [comp, info])

    return {"structuralts": (
        structuralts,
        "[comp, info] = structuralts(y, 'Period', 12, 'Horizon', 12)\n"
        "تجزیهٔ ساختاری سری زمانی (مدل ساختاری پایه): سطح و شیب "
        "تصادفی به‌علاوهٔ مؤلفهٔ فصلی ساختگی با دورهٔ Period که "
        "اثرهایش در هر چرخه مجموع صفر دارند؛ واریانس مؤلفه‌ها با "
        "درست‌نمایی بیشینهٔ پخشی و کالمن برآورد و مؤلفه‌ها با "
        "هموارساز RTS استخراج می‌شوند. comp شامل trend و slope "
        "و seasonal و irregular است و info الگوی فصلی یک چرخه، "
        "انحراف معیار مؤلفه‌ها و پیش‌بینی با خطای معیار را دارد. "
        "'Trend' یکی از 'linear' و 'level' و 'none' و "
        "'Seasonal' قابل خاموش‌کردن است.\n"
        "مثال: t = (1:120)'; [comp, info] = structuralts("
        "50 + 0.2*t + 5*sin(2*pi*t/12) + sin(7*t), 'Period', 12)",
        (-1, 2), "مالی و اقتصادسنجی")}
