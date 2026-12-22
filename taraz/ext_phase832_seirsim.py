"""Phase 832: seirsim -- deterministic SEIR epidemic ODE (RK4).

Adds a latent (exposed) compartment: dS=-beta*S*I/N,
dE=beta*S*I/N-sigma*E, dI=sigma*E-gamma*I, dR=gamma*I.
R0 = beta/gamma (the latent period delays but does not shrink
the epidemic); mean generation time = 1/sigma + 1/gamma.
"""
import math


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]
    multi_out = H["multi_out"]
    StructArray = H["StructArray"]

    def num(x):
        return np.array([[float(x)]])

    def sc(v, name):
        try:
            x = float(H["scalar"](v))
        except Exception:
            raise EvalError(f"seirsim: {name} اسکالر عددی است") \
                from None
        if not math.isfinite(x):
            raise EvalError(f"seirsim: {name} متناهی است")
        return x

    def seirsim(it, a):
        if not 7 <= len(a) <= 8:
            raise EvalError("seirsim هفت یا هشت ورودی می‌خواهد: "
                            "[traj, info] = seirsim(N, beta, sigma, "
                            "gamma, E0, I0, days, dt)")
        N = sc(a[0], "N")
        beta = sc(a[1], "beta")
        sigma = sc(a[2], "sigma")
        gamma = sc(a[3], "gamma")
        e0 = sc(a[4], "E0")
        i0 = sc(a[5], "I0")
        days = sc(a[6], "days")
        dt = sc(a[7], "dt") if len(a) == 8 else 0.05
        if N <= 0:
            raise EvalError("seirsim: N جمعیت مثبت است")
        if beta < 0:
            raise EvalError("seirsim: beta نرخ انتقال منفی "
                            "نمی‌شود")
        if sigma <= 0 or gamma <= 0:
            raise EvalError("seirsim: sigma و gamma نرخ‌های "
                            "مثبت‌اند (وارون دورهٔ نهفتگی و "
                            "عفونت‌زایی)")
        if e0 < 0 or i0 < 0 or e0 + i0 > N:
            raise EvalError("seirsim: E0 و I0 نامنفی و مجموعشان "
                            "دست‌بالای N است")
        if days != int(days) or not 1 <= days <= 3650:
            raise EvalError("seirsim: days عدد صحیح میان 1 و "
                            "3650 است")
        days = int(days)
        if not 0 < dt <= 1 or abs(round(1 / dt) * dt - 1) > 1e-9:
            raise EvalError("seirsim: dt باید مقسوم‌علیه یک روز "
                            "باشد (مانند 0.05 یا 0.1)")
        steps_per_day = int(round(1 / dt))
        if days * steps_per_day > 400000:
            raise EvalError("seirsim: شمار گام‌ها از سقف 400000 "
                            "گذشت؛ dt را بزرگ‌تر کن")

        def deriv(y):
            s, e, i, r = y
            infection = beta * s * i / N
            return np.array([-infection,
                             infection - sigma * e,
                             sigma * e - gamma * i,
                             gamma * i])

        y = np.array([N - e0 - i0, e0, i0, 0.0])
        traj = np.zeros((days + 1, 5))
        traj[0] = [0.0, y[0], y[1], y[2], y[3]]
        for day in range(1, days + 1):
            for _ in range(steps_per_day):
                k1 = deriv(y)
                k2 = deriv(y + 0.5 * dt * k1)
                k3 = deriv(y + 0.5 * dt * k2)
                k4 = deriv(y + dt * k3)
                y = y + dt * (k1 + 2 * k2 + 2 * k3 + k4) / 6
                y = np.maximum(y, 0.0)
            traj[day] = [float(day), y[0], y[1], y[2], y[3]]
        peak = int(np.argmax(traj[:, 3]))
        fields = ["R0", "generationTime", "peakI", "peakDay",
                  "peakE", "attackRate", "finalS"]
        row = {
            "R0": num(beta / gamma),
            "generationTime": num(1 / sigma + 1 / gamma),
            "peakI": num(traj[peak, 3]),
            "peakDay": num(traj[peak, 0]),
            "peakE": num(np.max(traj[:, 2])),
            "attackRate": num((N - traj[-1, 1]) / N),
            "finalS": num(traj[-1, 1]),
        }
        info = StructArray(fields, [[row]])
        return multi_out(it, [traj, info])

    return {
        "seirsim": (
            seirsim,
            "[traj, info] = seirsim(N, beta, sigma, gamma, E0, "
            "I0, days, dt)\n"
            "مدل قطعی SEIR با محفظهٔ نهفتهٔ E و انتگرال‌گیری "
            "RK4؛ traj ستون‌های [روز S E I R] را روزانه می‌دهد. "
            "sigma وارون دورهٔ نهفتگی و gamma وارون دورهٔ "
            "عفونت‌زایی است؛ R0 = beta/gamma و زمان نسل میانگین "
            "1/sigma+1/gamma. دورهٔ نهفتگی اوج را به تأخیر "
            "می‌اندازد ولی اندازهٔ نهایی همه‌گیری را همان "
            "R0 تعیین می‌کند. info اوج I و E، نرخ حمله و زمان "
            "نسل را می‌دهد.\n"
            "مثال: [traj, info] = seirsim(10000, 0.3, 0.2, 0.1, "
            "20, 10, 160)",
            (-1, 2), "سلامت و اپیدمیولوژی"),
    }
