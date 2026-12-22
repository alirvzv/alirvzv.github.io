"""Phase 436: adaptive backstepping control (backstepping).

backstepping(x0, theta, c1, c2, gamma, T) regulates the strict-
feedback plant

    x1dot = x2
    x2dot = u + theta * sin(x1)        (theta unknown constant)

by adaptive backstepping.  With z1 = x1, virtual control
alpha = -c1 z1, z2 = x2 - alpha, the control and update law

    u        = -z1 - c2 z2 - thetahat sin(x1) - c1 x2
    thetahatdot = gamma z2 sin(x1)

give V = (z1^2 + z2^2)/2 + (theta-thetahat)^2/(2 gamma) with
Vdot = -c1 z1^2 - c2 z2^2, so z -> 0 for every theta while the
estimate stays bounded (it converges to theta only under persistent
excitation, which regulation does not provide).  RK4 simulation;
returns [t, x, u, thetahat].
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

    def backstepping(it, a):
        if len(a) != 6:
            raise EvalError("backstepping شش ورودی می‌خواهد: "
                            "[t, x, u, th] = backstepping(x0, theta, "
                            "c1, c2, gamma, T)")
        try:
            xm = np.asarray(H["as_array"](a[0]), dtype=float)
        except Exception:
            raise EvalError("backstepping: x0 باید بردار عددی باشد") \
                from None
        if xm.size != 2 or not np.all(np.isfinite(xm)):
            raise EvalError("backstepping: x0 باید دوتایی و متناهی باشد")
        theta = scalar("backstepping", a[1], "theta")
        c1 = scalar("backstepping", a[2], "c1")
        c2 = scalar("backstepping", a[3], "c2")
        gamma = scalar("backstepping", a[4], "gamma")
        T = scalar("backstepping", a[5], "T")
        if c1 <= 0 or c2 <= 0 or gamma <= 0 or T <= 0:
            raise EvalError("backstepping: c1 و c2 و gamma و T باید "
                            "مثبت باشند")
        steps = int(min(200000, max(2000, np.ceil(T / 5e-4))))
        dt = T / steps

        def control(y):
            x1, x2, th = y
            z1 = x1
            z2 = x2 + c1 * x1
            return -z1 - c2 * z2 - th * np.sin(x1) - c1 * x2

        def f(y):
            x1, x2, th = y
            u = control(y)
            z2 = x2 + c1 * x1
            return np.array([x2, u + theta * np.sin(x1),
                             gamma * z2 * np.sin(x1)])

        y = np.array([xm.ravel()[0], xm.ravel()[1], 0.0])
        t = np.linspace(0, T, steps + 1)
        X = np.zeros((steps + 1, 2))
        U = np.zeros(steps + 1)
        TH = np.zeros(steps + 1)
        for k in range(steps + 1):
            X[k] = y[:2]
            U[k] = control(y)
            TH[k] = y[2]
            if k == steps:
                break
            k1 = f(y)
            k2 = f(y + dt / 2 * k1)
            k3 = f(y + dt / 2 * k2)
            k4 = f(y + dt * k3)
            y = y + dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
            if not np.all(np.isfinite(y)):
                raise EvalError("backstepping: شبیه‌سازی واگرا شد")
        return multi_out(it, [t.reshape(-1, 1), X, U.reshape(-1, 1),
                              TH.reshape(-1, 1)])

    return {"backstepping": (
        backstepping,
        "[t, x, u, th] = backstepping(x0, theta, c1, c2, gamma, T)\n"
        "پس‌گام تطبیقی برای گیاه فرم سخت‌گیر x1dot=x2 و "
        "x2dot=u+theta*sin(x1) با theta نامعلوم: کنترل مجازی و قانون "
        "به‌روزرسانی لیاپانوفی چنان‌اند که حالت به صفر می‌رسد و برآورد "
        "th کراندار می‌ماند، بی‌آن‌که theta دانسته شود.\n"
        "مثال: [t, x, u, th] = backstepping([1; 0], 3, 1, 1, 2, 10)",
        (6, 4), "کنترل و سیستم")}
