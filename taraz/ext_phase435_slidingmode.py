"""Phase 435: sliding-mode control simulation (slidingmode).

slidingmode(A, B, c, x0, eta, phi, T[, dist]) simulates the SISO
plant xdot = A x + B (u + dist) under sliding-mode control on the
surface s = c' x:

    u = u_eq - eta * sat(s / phi) / (c' B),
    u_eq = -(c' B)^-1 c' A x          (keeps sdot = 0 on surface)

so sdot = -eta sat(s/phi) + c' B dist: the surface is reached in
finite time whenever eta > |c' B dist|, and the boundary layer phi
trades chattering against steady sliding error.  RK4 integration
with a step small against both T and the boundary-layer dynamics.
Returns [t, x, u, s].
"""


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]
    multi_out = H["multi_out"]

    def mat(name, v):
        try:
            a = np.asarray(H["as_array"](v), dtype=float)
        except Exception:
            raise EvalError(f"{name}: ورودی باید ماتریس عددی باشد") \
                from None
        if a.ndim != 2 or a.size == 0 or not np.all(np.isfinite(a)):
            raise EvalError(f"{name}: ماتریس عددی ناتهی و متناهی لازم است")
        return a

    def scalar(name, v, what):
        try:
            s = float(H["scalar"](v))
        except EvalError:
            raise EvalError(f"{name}: {what} باید اسکالر باشد") from None
        if not np.isfinite(s):
            raise EvalError(f"{name}: {what} باید متناهی باشد")
        return s

    def slidingmode(it, a):
        if len(a) not in (7, 8):
            raise EvalError("slidingmode هفت یا هشت ورودی می‌خواهد: "
                            "[t, x, u, s] = slidingmode(A, B, c, x0, "
                            "eta, phi, T, dist)")
        A = mat("slidingmode", a[0])
        if A.shape[0] != A.shape[1]:
            raise EvalError("slidingmode: A باید مربعی باشد")
        n = A.shape[0]
        B = mat("slidingmode", a[1])
        if B.shape != (n, 1):
            raise EvalError("slidingmode: B باید ستونی هم‌سطر A باشد")
        b = B[:, 0]
        cm = mat("slidingmode", a[2])
        xm = mat("slidingmode", a[3])
        if cm.size != n or xm.size != n:
            raise EvalError("slidingmode: c و x0 باید nتایی باشند")
        c, x = cm.ravel(), xm.ravel().copy()
        eta = scalar("slidingmode", a[4], "eta")
        phi = scalar("slidingmode", a[5], "phi")
        T = scalar("slidingmode", a[6], "T")
        dist = scalar("slidingmode", a[7], "dist") \
            if len(a) == 8 else 0.0
        if eta <= 0 or phi <= 0 or T <= 0:
            raise EvalError("slidingmode: eta و phi و T باید مثبت باشند")
        cB = float(c @ b)
        if abs(cB) < 1e-12:
            raise EvalError("slidingmode: c'B صفر است؛ سطح لغزشی با "
                            "ورودی جفت نمی‌شود")
        steps = int(min(200000, max(2000, np.ceil(T / 1e-3))))
        dt = T / steps
        # boundary-layer time constant phi/eta must be resolved
        if dt > 0.2 * phi / eta:
            steps = int(min(2000000, np.ceil(T / (0.2 * phi / eta))))
            dt = T / steps

        def control(xv):
            s = float(c @ xv)
            sat = max(-1.0, min(1.0, s / phi))
            return (-(c @ A @ xv) - eta * sat) / cB, s

        def f(xv):
            u, _ = control(xv)
            return A @ xv + b * (u + dist)

        t = np.linspace(0, T, steps + 1)
        X = np.zeros((steps + 1, n))
        U = np.zeros(steps + 1)
        S = np.zeros(steps + 1)
        for k in range(steps + 1):
            X[k] = x
            U[k], S[k] = control(x)
            if k == steps:
                break
            k1 = f(x)
            k2 = f(x + dt / 2 * k1)
            k3 = f(x + dt / 2 * k2)
            k4 = f(x + dt * k3)
            x = x + dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
            if not np.all(np.isfinite(x)):
                raise EvalError("slidingmode: شبیه‌سازی واگرا شد")
        return multi_out(it, [t.reshape(-1, 1), X,
                              U.reshape(-1, 1), S.reshape(-1, 1)])

    return {"slidingmode": (
        slidingmode,
        "[t, x, u, s] = slidingmode(A, B, c, x0, eta, phi, T, dist)\n"
        "کنترل مد لغزشی گیاه تک‌ورودی xdot = Ax + B(u+dist) روی سطح "
        "s = c'x با کنترل معادل و جملهٔ کلیدزنی eta*sat(s/phi)؛ سطح در "
        "زمان متناهی گرفته می‌شود اگر eta از |c'B dist| بزرگ‌تر باشد و "
        "لایهٔ مرزی phi چترینگ را با خطای ماندگار معاوضه می‌کند.\n"
        "مثال: [t, x, u, s] = slidingmode([0 1; 0 0], [0; 1], [1; 1], "
        "[1; 0], 2, 0.05, 6)",
        (8, 4), "کنترل و سیستم")}
