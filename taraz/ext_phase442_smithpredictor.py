"""Phase 442: Smith predictor (smithpredictor).

smithpredictor(K, tau, theta, Kp, Ti, T) simulates a PI controller
on the FOPDT plant K e^{-theta s}/(tau s + 1) under a unit step,
twice: with a Smith predictor (the feedback signal is the measured
output plus the delay-free model output minus the delayed model
output, so the loop is tuned as if there were no dead time) and
with plain PI feedback of the same gains.  Returns [t, y, u, info]
for the Smith loop, with the plain loop's peak and settling data
in info for comparison.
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

    def smithpredictor(it, a):
        if len(a) != 6:
            raise EvalError("smithpredictor شش ورودی می‌خواهد: "
                            "[t, y, u, info] = smithpredictor(K, tau, "
                            "theta, Kp, Ti, T)")
        K = scalar("smithpredictor", a[0], "K")
        tau = scalar("smithpredictor", a[1], "tau")
        theta = scalar("smithpredictor", a[2], "theta")
        Kp = scalar("smithpredictor", a[3], "Kp")
        Ti = scalar("smithpredictor", a[4], "Ti")
        T = scalar("smithpredictor", a[5], "T")
        if K == 0 or tau <= 0 or theta < 0 or Ti <= 0 or T <= 0:
            raise EvalError("smithpredictor: K ناصفر، tau و Ti و T "
                            "مثبت و theta نامنفی است")
        steps = int(min(400000, max(4000, np.ceil(T / 1e-3))))
        dt = T / steps
        t = np.linspace(0, T, steps + 1)

        def simulate(smith):
            # states: plant xp, delay-free model xm0, delayed model
            # xm1, PI integrator xi
            state = np.zeros(4)
            U = np.zeros(steps + 1)
            Y = np.zeros(steps + 1)

            def delayed_u(k):
                pos = k - theta / dt
                if pos <= 0:
                    return 0.0
                i = int(np.floor(pos))
                if i >= k:
                    return U[k]
                frac = pos - i
                return U[i] * (1 - frac) + U[i + 1] * frac

            def deriv(st, k):
                xp, xm0, xm1, xi = st
                yfb = xp + (xm0 - xm1) if smith else xp
                e = 1.0 - yfb
                u = Kp * (e + xi / Ti)
                ud = delayed_u(k)
                return np.array([(-xp + K * ud) / tau,
                                 (-xm0 + K * u) / tau,
                                 (-xm1 + K * ud) / tau,
                                 e]), u

            for k in range(steps + 1):
                Y[k] = state[0]
                _, U[k] = deriv(state, k)
                if k == steps:
                    break
                d1, _ = deriv(state, k)
                d2, _ = deriv(state + dt / 2 * d1, k)
                d3, _ = deriv(state + dt / 2 * d2, k)
                d4, _ = deriv(state + dt * d3, k)
                state = state + dt / 6 * (d1 + 2 * d2 + 2 * d3 + d4)
                if not np.all(np.isfinite(state)) or \
                        np.max(np.abs(state)) > 1e8:
                    raise EvalError("smithpredictor: حلقه واگرا شد؛ "
                                    "بهره‌ها را کم کنید")
            return Y, U

        Y, U = simulate(True)
        Yp, _ = simulate(False)

        def iae(Yv):
            return float(np.trapz(np.abs(1 - Yv), t))

        fields = ["peak", "peakPlain", "iae", "iaePlain", "finalY",
                  "finalYPlain"]
        row = {"peak": np.array([[np.max(Y)]]),
               "peakPlain": np.array([[np.max(Yp)]]),
               "iae": np.array([[iae(Y)]]),
               "iaePlain": np.array([[iae(Yp)]]),
               "finalY": np.array([[Y[-1]]]),
               "finalYPlain": np.array([[Yp[-1]]])}
        info = StructArray(fields, [[row]])
        return multi_out(it, [t.reshape(-1, 1), Y.reshape(-1, 1),
                              U.reshape(-1, 1), info])

    return {"smithpredictor": (
        smithpredictor,
        "[t, y, u, info] = smithpredictor(K, tau, theta, Kp, Ti, T)\n"
        "پیش‌بین اسمیت برای گیاه FOPDT ‏K e^{-theta s}/(tau s+1) با "
        "کنترل‌کنندهٔ PI و پلهٔ واحد: بازخورد از خروجی بی‌تأخیر مدل "
        "ساخته می‌شود تا مرده‌زمان از حلقه بیرون رود؛ همان بهره‌ها بی "
        "پیش‌بین هم شبیه‌سازی و اوج و IAE هر دو در info مقایسه می‌شود.\n"
        "مثال: [t, y, u, info] = smithpredictor(1, 2, 3, 2, 2, 40)",
        (6, 4), "کنترل و سیستم")}
