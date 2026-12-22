"""Phase 445: event-triggered control (eventtriggered).

eventtriggered(A, B, K, x0, sigma, T) simulates xdot = A x + B u
with the held control u = -K x(t_k), updated only when the
triggering condition ||x(t_k) - x(t)|| >= sigma ||x(t)|| fires
(checked on a fine RK4 grid).  Returns [t, x, u, info] with the
event times, event count and minimum inter-event time in info;
comparing info.nEvents with the grid length shows the
communication saving against periodic control at the same rate.
"""


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]
    multi_out = H["multi_out"]
    StructArray = H["StructArray"]

    def mat(name, v):
        try:
            a = np.asarray(H["as_array"](v), dtype=float)
        except Exception:
            raise EvalError(f"{name}: ورودی باید ماتریس عددی باشد") \
                from None
        if a.ndim != 2 or a.size == 0 or not np.all(np.isfinite(a)):
            raise EvalError(f"{name}: ماتریس عددی ناتهی و متناهی لازم است")
        return a

    def eventtriggered(it, a):
        if len(a) != 6:
            raise EvalError("eventtriggered شش ورودی می‌خواهد: "
                            "[t, x, u, info] = eventtriggered(A, B, "
                            "K, x0, sigma, T)")
        A = mat("eventtriggered", a[0])
        if A.shape[0] != A.shape[1]:
            raise EvalError("eventtriggered: A باید مربعی باشد")
        n = A.shape[0]
        B = mat("eventtriggered", a[1])
        K = mat("eventtriggered", a[2])
        xm = mat("eventtriggered", a[3])
        if B.shape[0] != n or K.shape[1] != n or \
                K.shape[0] != B.shape[1] or xm.size != n:
            raise EvalError("eventtriggered: ابعاد B و K و x0 نمی‌خواند")
        try:
            sigma = float(H["scalar"](a[4]))
            T = float(H["scalar"](a[5]))
        except EvalError:
            raise EvalError("eventtriggered: sigma و T اسکالرند") \
                from None
        if sigma <= 0 or T <= 0 or not np.isfinite(sigma + T):
            raise EvalError("eventtriggered: sigma و T مثبت‌اند")
        if np.max(np.linalg.eigvals(A - B @ K).real) >= 0:
            raise EvalError("eventtriggered: K حلقهٔ پیوسته را پایدار "
                            "نمی‌کند")

        steps = int(min(400000, max(4000, np.ceil(T / 2.5e-4))))
        dt = T / steps
        t = np.linspace(0, T, steps + 1)
        x = xm.ravel().copy()
        x_held = x.copy()
        u_held = -K @ x_held
        events = [0.0]
        X = np.zeros((steps + 1, n))
        U = np.zeros((steps + 1, B.shape[1]))
        for k in range(steps + 1):
            X[k] = x
            U[k] = u_held
            if k == steps:
                break
            def f(xv):
                return A @ xv + B @ u_held
            d1 = f(x)
            d2 = f(x + dt / 2 * d1)
            d3 = f(x + dt / 2 * d2)
            d4 = f(x + dt * d3)
            x = x + dt / 6 * (d1 + 2 * d2 + 2 * d3 + d4)
            if not np.all(np.isfinite(x)):
                raise EvalError("eventtriggered: حلقه واگرا شد")
            if np.linalg.norm(x_held - x) >= sigma * np.linalg.norm(x):
                x_held = x.copy()
                u_held = -K @ x_held
                events.append(t[k + 1])
        events = np.array(events)
        gaps = np.diff(events)
        fields = ["eventTimes", "nEvents", "minInterEvent",
                  "meanInterEvent", "finalNorm"]
        row = {"eventTimes": events.reshape(-1, 1),
               "nEvents": np.array([[float(len(events))]]),
               "minInterEvent": np.array(
                   [[np.min(gaps) if len(gaps) else T]]),
               "meanInterEvent": np.array(
                   [[np.mean(gaps) if len(gaps) else T]]),
               "finalNorm": np.array([[np.linalg.norm(X[-1])]])}
        info = StructArray(fields, [[row]])
        return multi_out(it, [t.reshape(-1, 1), X, U, info])

    return {"eventtriggered": (
        eventtriggered,
        "[t, x, u, info] = eventtriggered(A, B, K, x0, sigma, T)\n"
        "کنترل رویدادمحور: فرمان u=-K x(t_k) نگه داشته می‌شود و فقط وقتی "
        "شرط ||x(t_k)-x(t)|| >= sigma||x(t)|| برقرار شود به‌روز می‌شود؛ "
        "زمان رویدادها و شمارشان و کمینهٔ فاصلهٔ میان رویدادها در info "
        "است تا صرفهٔ ارتباطی برابر کنترل دوره‌ای سنجیده شود.\n"
        "مثال: [t, x, u, info] = eventtriggered([0 1; 0 0], [0; 1], "
        "[1 1.4], [1; 0], 0.1, 10)",
        (6, 4), "کنترل و سیستم")}
