"""Phase 441: internal model control (internalmodel).

internalmodel(K, tau, theta, lambda, T[, Kp, taup, thetap])
simulates IMC for the FOPDT plant K e^{-theta s}/(tau s + 1) under
a unit step.  The IMC controller Q = (tau s + 1)/(K (lambda s + 1))
inverts the delay-free model part; lambda is the single tuning
knob (closed-loop time constant under a perfect model).  Optional
Kp/taup/thetap make the true plant differ from the model, showing
the offset-free property under mismatch.  info also carries the
equivalent IMC-PID gains (Rivera-Morari): Kp, Ti, Td.  Returns
[t, y, u, info].
"""


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]
    multi_out = H["multi_out"]
    StructArray = H["StructArray"]

    def scalar(name, v, what):
        try:
            s = float(H["scalar"](v))
        except EvalError:
            raise EvalError(f"{name}: {what} باید اسکالر باشد") from None
        if not np.isfinite(s):
            raise EvalError(f"{name}: {what} باید متناهی باشد")
        return s

    def internalmodel(it, a):
        if len(a) not in (5, 8):
            raise EvalError("internalmodel پنج یا هشت ورودی می‌خواهد: "
                            "[t, y, u, info] = internalmodel(K, tau, "
                            "theta, lambda, T, Kp, taup, thetap)")
        K = scalar("internalmodel", a[0], "K")
        tau = scalar("internalmodel", a[1], "tau")
        theta = scalar("internalmodel", a[2], "theta")
        lam = scalar("internalmodel", a[3], "lambda")
        T = scalar("internalmodel", a[4], "T")
        Kp, taup, thetap = K, tau, theta
        if len(a) == 8:
            Kp = scalar("internalmodel", a[5], "Kp")
            taup = scalar("internalmodel", a[6], "taup")
            thetap = scalar("internalmodel", a[7], "thetap")
        if K == 0 or Kp == 0 or tau <= 0 or taup <= 0 or lam <= 0 \
                or T <= 0 or theta < 0 or thetap < 0:
            raise EvalError("internalmodel: K ناصفر، tau و lambda و T "
                            "مثبت و theta نامنفی است")
        steps = int(min(400000, max(4000, np.ceil(T / 1e-3))))
        dt = T / steps
        t = np.linspace(0, T, steps + 1)
        U = np.zeros(steps + 1)
        Y = np.zeros(steps + 1)

        def delayed(hist, delay, k):
            # value of hist at time t_k - delay, linear interp, 0 before
            pos = k - delay / dt
            if pos <= 0:
                return 0.0
            i = int(np.floor(pos))
            if i >= k:
                return hist[k]
            frac = pos - i
            return hist[i] * (1 - frac) + hist[i + 1] * frac

        # states: plant xp, model xm, controller xq
        xp = xm = xq = 0.0

        def deriv(state, k, u_hist):
            xp_, xm_, xq_ = state
            ym = xm_
            v = 1.0 - (xp_ - ym)
            u = (tau / lam * v + (1 - tau / lam) / lam * xq_) / K
            # delayed inputs use stored history (explicit in delay)
            up = delayed(u_hist, thetap, k)
            um = delayed(u_hist, theta, k)
            return np.array([(-xp_ + Kp * up) / taup,
                             (-xm_ + K * um) / tau,
                             -xq_ / lam + v]), u

        state = np.zeros(3)
        for k in range(steps + 1):
            Y[k] = state[0]
            _, U[k] = deriv(state, k, U)
            if k == steps:
                break
            d1, _ = deriv(state, k, U)
            d2, _ = deriv(state + dt / 2 * d1, k, U)
            d3, _ = deriv(state + dt / 2 * d2, k, U)
            d4, _ = deriv(state + dt * d3, k, U)
            state = state + dt / 6 * (d1 + 2 * d2 + 2 * d3 + d4)
            if not np.all(np.isfinite(state)):
                raise EvalError("internalmodel: شبیه‌سازی واگرا شد")
        pid_kp = (tau + theta / 2) / (K * (lam + theta / 2))
        pid_ti = tau + theta / 2
        pid_td = tau * theta / (2 * tau + theta) if theta > 0 else 0.0
        fields = ["pidKp", "pidTi", "pidTd", "finalY", "overshoot"]
        row = {"pidKp": np.array([[pid_kp]]),
               "pidTi": np.array([[pid_ti]]),
               "pidTd": np.array([[pid_td]]),
               "finalY": np.array([[Y[-1]]]),
               "overshoot": np.array([[max(0.0, np.max(Y) - 1.0)]])}
        info = StructArray(fields, [[row]])
        return multi_out(it, [t.reshape(-1, 1), Y.reshape(-1, 1),
                              U.reshape(-1, 1), info])

    return {"internalmodel": (
        internalmodel,
        "[t, y, u, info] = internalmodel(K, tau, theta, lambda, T, "
        "Kp, taup, thetap)\n"
        "کنترل مدل داخلی برای گیاه FOPDT ‏K e^{-theta s}/(tau s+1) با "
        "پلهٔ واحد: کنترل‌کننده وارون بخش بی‌تأخیر مدل با فیلتر lambda "
        "است؛ سه ورودی آخر گیاه واقعی را از مدل جدا می‌کند تا بی‌افست‌بودن "
        "زیر ناهمخوانی دیده شود و بهره‌های PID معادل در info است.\n"
        "مثال: [t, y, u, info] = internalmodel(2, 5, 1, 2, 30)",
        (8, 4), "کنترل و سیستم")}
