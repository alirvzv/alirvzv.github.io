"""Phase 831: sirsim -- deterministic SIR epidemic ODE (RK4).

Distinct from epidemicsim (agent-based, stochastic): this is the
classical compartmental ODE dS=-beta*S*I/N, dI=beta*S*I/N-gamma*I,
dR=gamma*I integrated with fixed-step RK4 and sampled daily.
R0 = beta/gamma; the peak occurs when S crosses N/R0.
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
            raise EvalError(f"sirsim: {name} اسکالر عددی است") \
                from None
        if not math.isfinite(x):
            raise EvalError(f"sirsim: {name} متناهی است")
        return x

    def sirsim(it, a):
        if not 5 <= len(a) <= 6:
            raise EvalError("sirsim پنج یا شش ورودی می‌خواهد: "
                            "[traj, info] = sirsim(N, beta, gamma, "
                            "I0, days, dt)")
        N = sc(a[0], "N")
        beta = sc(a[1], "beta")
        gamma = sc(a[2], "gamma")
        i0 = sc(a[3], "I0")
        days = sc(a[4], "days")
        dt = sc(a[5], "dt") if len(a) == 6 else 0.05
        if N <= 0:
            raise EvalError("sirsim: N جمعیت مثبت است")
        if beta < 0:
            raise EvalError("sirsim: beta نرخ انتقال منفی نمی‌شود")
        if gamma <= 0:
            raise EvalError("sirsim: gamma نرخ بهبود مثبت است")
        if not 0 <= i0 <= N:
            raise EvalError("sirsim: I0 میان 0 و N است")
        if days != int(days) or not 1 <= days <= 3650:
            raise EvalError("sirsim: days عدد صحیح میان 1 و "
                            "3650 است")
        days = int(days)
        if not 0 < dt <= 1 or abs(round(1 / dt) * dt - 1) > 1e-9:
            raise EvalError("sirsim: dt باید مقسوم‌علیه یک روز "
                            "باشد (مانند 0.05 یا 0.1)")
        steps_per_day = int(round(1 / dt))
        if days * steps_per_day > 400000:
            raise EvalError("sirsim: شمار گام‌ها از سقف 400000 "
                            "گذشت؛ dt را بزرگ‌تر کن")

        def deriv(y):
            s, i, r = y
            infection = beta * s * i / N
            return np.array([-infection,
                             infection - gamma * i,
                             gamma * i])

        y = np.array([N - i0, i0, 0.0])
        traj = np.zeros((days + 1, 4))
        traj[0] = [0.0, y[0], y[1], y[2]]
        for day in range(1, days + 1):
            for _ in range(steps_per_day):
                k1 = deriv(y)
                k2 = deriv(y + 0.5 * dt * k1)
                k3 = deriv(y + 0.5 * dt * k2)
                k4 = deriv(y + dt * k3)
                y = y + dt * (k1 + 2 * k2 + 2 * k3 + k4) / 6
                y = np.maximum(y, 0.0)
            traj[day] = [float(day), y[0], y[1], y[2]]
        r0 = beta / gamma
        peak = int(np.argmax(traj[:, 2]))
        fields = ["R0", "peakI", "peakDay", "attackRate",
                  "herdThreshold", "finalS", "finalR"]
        row = {
            "R0": num(r0),
            "peakI": num(traj[peak, 2]),
            "peakDay": num(traj[peak, 0]),
            "attackRate": num((N - traj[-1, 1]) / N),
            "herdThreshold": num(1 - 1 / r0) if r0 > 1 else num(0),
            "finalS": num(traj[-1, 1]),
            "finalR": num(traj[-1, 3]),
        }
        info = StructArray(fields, [[row]])
        return multi_out(it, [traj, info])

    return {
        "sirsim": (
            sirsim,
            "[traj, info] = sirsim(N, beta, gamma, I0, days, dt)\n"
            "مدل قطعی SIR با معادلات دیفرانسیل و انتگرال‌گیری "
            "RK4؛ traj ستون‌های [روز S I R] را روزانه می‌دهد و "
            "dt گام داخلی است (پیش‌فرض 0.05 روز). beta نرخ "
            "انتقال و gamma نرخ بهبود است و R0 = beta/gamma. "
            "info عدد بازتولید R0، اوج مبتلایان و روز آن، نرخ "
            "حملهٔ نهایی و آستانهٔ ایمنی گله‌ای 1-1/R0 را "
            "می‌دهد. با epidemicsim عامل‌محور و تصادفی فرق دارد: "
            "این‌جا مسیر قطعی و هموار است.\n"
            "مثال: [traj, info] = sirsim(10000, 0.3, 0.1, 10, 120)",
            (-1, 2), "سلامت و اپیدمیولوژی"),
    }
