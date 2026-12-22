"""Phase 437: model-reference adaptive control (adaptivecontrol).

adaptivecontrol(a, b, am, bm, r, T, gamma) runs Lyapunov MRAC for
the first-order plant ydot = -a y + b u (a, b unknown to the
controller; only sign(b) is used) tracking the reference model
ymdot = -am ym + bm r under a constant command r.  With
u = theta_r r + theta_y y and e = y - ym, the update law

    theta_rdot = -gamma sign(b) e r
    theta_ydot = -gamma sign(b) e y

makes V = e^2/2 + |b| ||theta - theta*||^2/(2 gamma) decay as
Vdot = -am e^2, where the ideal gains are theta_r* = bm/b and
theta_y* = (a - am)/b.  RK4 simulation; returns
[t, y, ym, u, theta] with theta rows [theta_r, theta_y].
"""


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]
    multi_out = H["multi_out"]

    def scalar(name, v, what):
        try:
            s = float(H["scalar"](v))
        except EvalError:
            raise EvalError(f"{name}: {what} باید اسکالر باشد") from None
        if not np.isfinite(s):
            raise EvalError(f"{name}: {what} باید متناهی باشد")
        return s

    def adaptivecontrol(it, a):
        if len(a) != 7:
            raise EvalError("adaptivecontrol هفت ورودی می‌خواهد: "
                            "[t, y, ym, u, theta] = "
                            "adaptivecontrol(a, b, am, bm, r, T, gamma)")
        av = scalar("adaptivecontrol", a[0], "a")
        b = scalar("adaptivecontrol", a[1], "b")
        am = scalar("adaptivecontrol", a[2], "am")
        bm = scalar("adaptivecontrol", a[3], "bm")
        r = scalar("adaptivecontrol", a[4], "r")
        T = scalar("adaptivecontrol", a[5], "T")
        gamma = scalar("adaptivecontrol", a[6], "gamma")
        if b == 0:
            raise EvalError("adaptivecontrol: b گیاه صفر نمی‌شود")
        if am <= 0 or T <= 0 or gamma <= 0:
            raise EvalError("adaptivecontrol: am و T و gamma باید مثبت "
                            "باشند")
        sgn = 1.0 if b > 0 else -1.0
        steps = int(min(400000, max(2000, np.ceil(T / 5e-4))))
        dt = T / steps

        def f(y):
            yy, ym, thr, thy = y
            u = thr * r + thy * yy
            e = yy - ym
            return np.array([-av * yy + b * u,
                             -am * ym + bm * r,
                             -gamma * sgn * e * r,
                             -gamma * sgn * e * yy])

        y = np.zeros(4)
        t = np.linspace(0, T, steps + 1)
        Y = np.zeros(steps + 1)
        YM = np.zeros(steps + 1)
        U = np.zeros(steps + 1)
        TH = np.zeros((steps + 1, 2))
        for k in range(steps + 1):
            Y[k], YM[k] = y[0], y[1]
            TH[k] = y[2:]
            U[k] = y[2] * r + y[3] * y[0]
            if k == steps:
                break
            k1 = f(y)
            k2 = f(y + dt / 2 * k1)
            k3 = f(y + dt / 2 * k2)
            k4 = f(y + dt * k3)
            y = y + dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
            if not np.all(np.isfinite(y)):
                raise EvalError("adaptivecontrol: شبیه‌سازی واگرا شد")
        return multi_out(it, [t.reshape(-1, 1), Y.reshape(-1, 1),
                              YM.reshape(-1, 1), U.reshape(-1, 1), TH])

    return {"adaptivecontrol": (
        adaptivecontrol,
        "[t, y, ym, u, theta] = adaptivecontrol(a, b, am, bm, r, T, "
        "gamma)\n"
        "کنترل تطبیقی مدل مرجع (MRAC لیاپانوفی) برای گیاه مرتبه‌یک "
        "ydot=-ay+bu با a و b نامعلوم (فقط علامت b به کار می‌رود) و مدل "
        "مرجع ymdot=-am*ym+bm*r با فرمان ثابت r؛ خطای ردیابی به صفر "
        "می‌رسد و بهره‌های theta به مقادیر ایده‌آل bm/b و (a-am)/b "
        "نزدیک می‌شوند.\n"
        "مثال: [t, y, ym, u, theta] = adaptivecontrol(1, 2, 3, 3, 1, "
        "20, 5)",
        (7, 5), "کنترل و سیستم")}
