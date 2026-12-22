"""Phase 431: constrained model predictive control (mpc).

mpc(A, B, x0, Q, R, N, umin, umax, steps) runs receding-horizon
control of the discrete plant x+ = A x + B u.  At each step the
finite-horizon quadratic program

    min  sum_{k=0}^{N-1} (x_k' Q x_k + u_k' R u_k) + x_N' P x_N
    s.t. umin <= u_k <= umax

is solved exactly as a box-constrained least-squares problem
(Cholesky factor of the condensed Hessian + BVLS via
scipy.optimize.lsq_linear), where P is the discrete algebraic
Riccati solution, so the unconstrained limit coincides with dlqr.
Only the first move is applied, then the horizon recedes.
"""


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]
    multi_out = H["multi_out"]
    StructArray = H["StructArray"]

    def mat(name, v, square=False):
        try:
            a = np.asarray(H["as_array"](v), dtype=float)
        except Exception:
            raise EvalError(f"{name}: ورودی باید ماتریس عددی باشد") \
                from None
        if a.ndim != 2 or a.size == 0 or not np.all(np.isfinite(a)):
            raise EvalError(f"{name}: ماتریس عددی ناتهی و متناهی لازم است")
        if square and a.shape[0] != a.shape[1]:
            raise EvalError(f"{name}: ماتریس باید مربعی باشد")
        return a

    def vec(name, v, n, what):
        a = mat(name, v)
        if a.size == 1:
            return np.full(n, a[0, 0])
        if a.size != n or min(a.shape) != 1:
            raise EvalError(f"{name}: {what} باید بردار {n}تایی یا اسکالر باشد")
        return a.ravel()

    def mpc(it, a):
        if len(a) != 9:
            raise EvalError("mpc نه ورودی می‌خواهد: [U, X, info] = "
                            "mpc(A, B, x0, Q, R, N, umin, umax, steps)")
        A = mat("mpc", a[0], square=True)
        n = A.shape[0]
        B = mat("mpc", a[1])
        if B.shape[0] != n:
            raise EvalError("mpc: B باید هم‌سطر A باشد")
        m = B.shape[1]
        x = vec("mpc", a[2], n, "x0")
        Q = mat("mpc", a[3], square=True)
        R = mat("mpc", a[4], square=True)
        if Q.shape[0] != n or R.shape[0] != m:
            raise EvalError("mpc: اندازهٔ Q و R با A و B نمی‌خواند")
        Q = (Q + Q.T) / 2
        R = (R + R.T) / 2
        if np.min(np.linalg.eigvalsh(Q)) < -1e-10:
            raise EvalError("mpc: Q باید نیمه‌معین مثبت باشد")
        if np.min(np.linalg.eigvalsh(R)) <= 0:
            raise EvalError("mpc: R باید معین مثبت باشد")
        try:
            N = int(H["scalar"](a[5]))
            steps = int(H["scalar"](a[8]))
        except EvalError:
            raise EvalError("mpc: N و steps باید عدد صحیح باشند") from None
        if N < 1 or steps < 1 or N > 200 or steps > 5000:
            raise EvalError("mpc: افق میان ۱ تا ۲۰۰ و گام‌ها میان ۱ تا "
                            "۵۰۰۰ است")
        umin = vec("mpc", a[6], m, "umin")
        umax = vec("mpc", a[7], m, "umax")
        if np.any(umin > umax):
            raise EvalError("mpc: umin نباید از umax بزرگ‌تر باشد")

        from scipy.linalg import solve_discrete_are
        from scipy.optimize import lsq_linear
        try:
            P = solve_discrete_are(A, B, Q, R)
        except Exception:
            raise EvalError("mpc: معادلهٔ ریکاتی گسسته جواب پایدارساز "
                            "ندارد؛ (A,B) پایدارپذیر و (Q,A) آشکارپذیر "
                            "باشد") from None
        P = (P + P.T) / 2

        # Condensed prediction: X = Phi x0 + Gamma U.
        Phi = np.zeros((N * n, n))
        Gamma = np.zeros((N * n, N * m))
        Ak = np.eye(n)
        powers = [np.eye(n)]
        for _ in range(N):
            powers.append(powers[-1] @ A)
        for k in range(N):
            Phi[k * n:(k + 1) * n] = powers[k + 1]
            for j in range(k + 1):
                Gamma[k * n:(k + 1) * n, j * m:(j + 1) * m] = \
                    powers[k - j] @ B
        Qbar = np.zeros((N * n, N * n))
        for k in range(N - 1):
            Qbar[k * n:(k + 1) * n, k * n:(k + 1) * n] = Q
        Qbar[(N - 1) * n:, (N - 1) * n:] = P
        Rbar = np.kron(np.eye(N), R)
        Hess = Gamma.T @ Qbar @ Gamma + Rbar
        Hess = (Hess + Hess.T) / 2
        # cost = U' Hess U + 2 g' U + const, g = Gamma' Qbar Phi x0.
        # Cholesky Hess = L L' turns it into ||L' U + L^-1 g||^2 + c.
        try:
            L = np.linalg.cholesky(Hess)
        except np.linalg.LinAlgError:
            raise EvalError("mpc: هسیان مسئله معین مثبت نشد") from None
        GtQPhi = Gamma.T @ Qbar @ Phi
        lo = np.tile(umin, N)
        hi = np.tile(umax, N)

        X = np.zeros((steps + 1, n))
        U = np.zeros((steps, m))
        X[0] = x
        total_cost = 0.0
        active = 0
        for k in range(steps):
            g = GtQPhi @ x
            rhs = -np.linalg.solve(L, g)
            sol = lsq_linear(L.T, rhs, bounds=(lo, hi),
                             method="bvls", tol=1e-12)
            u = sol.x[:m]
            if np.any(np.abs(u - umin) < 1e-9) or \
                    np.any(np.abs(u - umax) < 1e-9):
                active += 1
            U[k] = u
            total_cost += float(x @ Q @ x + u @ R @ u)
            x = A @ x + B @ u
            X[k + 1] = x
        fields = ["cost", "maxAbsU", "activeSteps", "finalNorm",
                  "terminalP"]
        row = {"cost": np.array([[total_cost]]),
               "maxAbsU": np.array([[np.max(np.abs(U))]]),
               "activeSteps": np.array([[float(active)]]),
               "finalNorm": np.array([[np.linalg.norm(x)]]),
               "terminalP": P}
        info = StructArray(fields, [[row]])
        return multi_out(it, [U, X, info])

    return {"mpc": (
        mpc,
        "[U, X, info] = mpc(A, B, x0, Q, R, N, umin, umax, steps)\n"
        "کنترل پیش‌بین مدل با قید ورودی برای گیاه گسستهٔ x+ = Ax + Bu: "
        "در هر گام برنامهٔ درجه‌دوی افق N با هزینهٔ پایانی ریکاتی (P از "
        "DARE) و قید umin <= u <= umax دقیق حل می‌شود، فقط حرکت نخست "
        "اعمال و افق جلو کشیده می‌شود؛ U فرمان‌ها، X مسیر حالت و info "
        "هزینه و شمار گام‌های فعال قید است. بی‌قید، همان dlqr می‌شود.\n"
        "مثال: [U, X, info] = mpc([1 1; 0 1], [0.5; 1], [2; 0], "
        "eye(2), 0.1, 10, -1, 1, 30)",
        (9, 3), "کنترل و سیستم")}
