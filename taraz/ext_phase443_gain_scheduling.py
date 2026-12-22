"""Phase 443: gain scheduling for an LPV plant (gain_scheduling).

gain_scheduling(A0, A1, B, Q, R, rhoGrid, rhoTraj, T) designs LQR
gains K(rho) for the parameter-varying plant

    xdot = (A0 + rho A1) x + B u,   u = -K(rho) x

at each grid point of rhoGrid (continuous CARE), linearly
interpolates the gain in rho, and simulates the closed loop along
the scheduling trajectory rhoTraj (samples spread over [0, T],
x0 = ones).  Returns [t, x, u, Kgrid] with Kgrid stacked
vertically, one m-by-n gain per grid point.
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

    def gain_scheduling(it, a):
        if len(a) != 8:
            raise EvalError("gain_scheduling هشت ورودی می‌خواهد: "
                            "[t, x, u, Kgrid] = gain_scheduling(A0, "
                            "A1, B, Q, R, rhoGrid, rhoTraj, T)")
        A0 = mat("gain_scheduling", a[0])
        A1 = mat("gain_scheduling", a[1])
        if A0.shape[0] != A0.shape[1] or A1.shape != A0.shape:
            raise EvalError("gain_scheduling: A0 و A1 مربعی و هم‌اندازه‌اند")
        n = A0.shape[0]
        B = mat("gain_scheduling", a[2])
        Q = mat("gain_scheduling", a[3])
        R = mat("gain_scheduling", a[4])
        if B.shape[0] != n or Q.shape != (n, n) or \
                R.shape != (B.shape[1], B.shape[1]):
            raise EvalError("gain_scheduling: ابعاد B و Q و R نمی‌خواند")
        m = B.shape[1]
        grid_m = mat("gain_scheduling", a[5])
        traj_m = mat("gain_scheduling", a[6])
        if min(grid_m.shape) != 1 or min(traj_m.shape) != 1 or \
                grid_m.size < 2 or traj_m.size < 2:
            raise EvalError("gain_scheduling: rhoGrid و rhoTraj بردارند")
        grid = grid_m.ravel()
        traj = traj_m.ravel()
        if np.any(np.diff(grid) <= 0):
            raise EvalError("gain_scheduling: rhoGrid صعودی است")
        try:
            T = float(H["scalar"](a[7]))
        except EvalError:
            raise EvalError("gain_scheduling: T اسکالر است") from None
        if T <= 0 or not np.isfinite(T):
            raise EvalError("gain_scheduling: T مثبت است")

        from scipy.linalg import solve_continuous_are
        gains = []
        for rho in grid:
            try:
                P = solve_continuous_are(A0 + rho * A1, B, Q, R)
            except Exception:
                raise EvalError(f"gain_scheduling: در rho={rho:g} "
                                "ریکاتی جواب پایدارساز ندارد") from None
            gains.append(np.linalg.solve(R, B.T @ P))
        Kgrid = np.vstack(gains)

        def gain_at(rho):
            rho = min(max(rho, grid[0]), grid[-1])
            j = int(np.searchsorted(grid, rho) - 1)
            j = min(max(j, 0), len(grid) - 2)
            w = (rho - grid[j]) / (grid[j + 1] - grid[j])
            return (1 - w) * gains[j] + w * gains[j + 1]

        steps = int(min(400000, max(4000, np.ceil(T / 1e-3))))
        dt = T / steps
        t = np.linspace(0, T, steps + 1)
        traj_t = np.linspace(0, T, len(traj))
        x = np.ones(n)
        X = np.zeros((steps + 1, n))
        U = np.zeros((steps + 1, m))

        def f(xv, tt):
            rho = float(np.interp(tt, traj_t, traj))
            return (A0 + rho * A1 - B @ gain_at(rho)) @ xv, rho

        for k in range(steps + 1):
            X[k] = x
            rho = float(np.interp(t[k], traj_t, traj))
            U[k] = -gain_at(rho) @ x
            if k == steps:
                break
            d1, _ = f(x, t[k])
            d2, _ = f(x + dt / 2 * d1, t[k] + dt / 2)
            d3, _ = f(x + dt / 2 * d2, t[k] + dt / 2)
            d4, _ = f(x + dt * d3, t[k] + dt)
            x = x + dt / 6 * (d1 + 2 * d2 + 2 * d3 + d4)
            if not np.all(np.isfinite(x)):
                raise EvalError("gain_scheduling: حلقه واگرا شد")
        return multi_out(it, [t.reshape(-1, 1), X, U, Kgrid])

    return {"gain_scheduling": (
        gain_scheduling,
        "[t, x, u, Kgrid] = gain_scheduling(A0, A1, B, Q, R, rhoGrid, "
        "rhoTraj, T)\n"
        "زمان‌بندی بهره برای گیاه LPV ‏xdot=(A0+rho A1)x+Bu: بهرهٔ LQR "
        "در هر نقطهٔ شبکهٔ rhoGrid طراحی و در rho درون‌یابی خطی می‌شود و "
        "حلقهٔ بسته در امتداد مسیر rhoTraj روی [0,T] با x0=ones "
        "شبیه‌سازی می‌شود؛ Kgrid بهره‌های شبکه‌ای را روی هم می‌چیند.\n"
        "مثال: [t, x, u, Kg] = gain_scheduling([0 1; -1 -0.1], "
        "[0 0; -3 0], [0; 1], eye(2), 1, [0 0.5 1], "
        "0.5+0.5*sin(linspace(0, 6, 50)), 10)",
        (8, 4), "کنترل و سیستم")}
