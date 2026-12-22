"""Phase 432: H-infinity synthesis (hinfsyn).

hinfsyn(A, B1, B2, C1, C2, D12, D21) designs a full-order dynamic
output-feedback controller for the generalized plant

    xdot = A x + B1 w + B2 u
    z    = C1 x + D12 u          (D11 = 0)
    y    = C2 x + D21 w          (D22 = 0)

by the Doyle-Glover-Khargonekar-Francis two-Riccati construction
with bisection on gamma.  A gamma is feasible when both Riccati
equations have positive-semidefinite stabilizing solutions X, Y
with rho(X Y) < gamma^2.  Returns the controller as a struct
K.A/K.B/K.C/K.D, the achieved gamma and diagnostics.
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

    def hinfsyn(it, a):
        if len(a) != 7:
            raise EvalError("hinfsyn هفت ورودی می‌خواهد: [K, gamma, "
                            "info] = hinfsyn(A, B1, B2, C1, C2, D12, D21)")
        A = mat("hinfsyn", a[0])
        if A.shape[0] != A.shape[1]:
            raise EvalError("hinfsyn: A باید مربعی باشد")
        n = A.shape[0]
        B1, B2 = mat("hinfsyn", a[1]), mat("hinfsyn", a[2])
        C1, C2 = mat("hinfsyn", a[3]), mat("hinfsyn", a[4])
        D12, D21 = mat("hinfsyn", a[5]), mat("hinfsyn", a[6])
        if B1.shape[0] != n or B2.shape[0] != n or \
                C1.shape[1] != n or C2.shape[1] != n:
            raise EvalError("hinfsyn: ابعاد B1/B2/C1/C2 با A نمی‌خواند")
        nw, nu = B1.shape[1], B2.shape[1]
        nz, ny = C1.shape[0], C2.shape[0]
        if D12.shape != (nz, nu) or D21.shape != (ny, nw):
            raise EvalError("hinfsyn: ابعاد D12 یا D21 نادرست است")
        R1 = D12.T @ D12
        R2 = D21 @ D21.T
        if np.min(np.linalg.eigvalsh(R1)) <= 1e-12:
            raise EvalError("hinfsyn: D12 باید رتبهٔ ستونی کامل داشته باشد")
        if np.min(np.linalg.eigvalsh(R2)) <= 1e-12:
            raise EvalError("hinfsyn: D21 باید رتبهٔ سطری کامل داشته باشد")

        from scipy.linalg import solve_continuous_are as care

        def solve_xy(g):
            """(X, Y) at gamma g, or None when infeasible."""
            Ba = np.hstack([B2, B1])
            Ra = np.zeros((nu + nw, nu + nw))
            Ra[:nu, :nu] = R1
            Ra[nu:, nu:] = -g * g * np.eye(nw)
            Sa = np.hstack([C1.T @ D12, np.zeros((n, nw))])
            Bb = np.hstack([C2.T, C1.T])
            Rb = np.zeros((ny + nz, ny + nz))
            Rb[:ny, :ny] = R2
            Rb[ny:, ny:] = -g * g * np.eye(nz)
            Sb = np.hstack([B1 @ D21.T, np.zeros((n, nz))])
            try:
                X = care(A, Ba, C1.T @ C1, Ra, s=Sa)
                Y = care(A.T, Bb, B1 @ B1.T, Rb, s=Sb)
            except Exception:
                return None
            X = (X + X.T) / 2
            Y = (Y + Y.T) / 2
            if not (np.all(np.isfinite(X)) and np.all(np.isfinite(Y))):
                return None
            tol = 1e-8 * (1 + np.max(np.abs(X)) + np.max(np.abs(Y)))
            if np.min(np.linalg.eigvalsh(X)) < -tol or \
                    np.min(np.linalg.eigvalsh(Y)) < -tol:
                return None
            rho = np.max(np.abs(np.linalg.eigvals(X @ Y)))
            if rho >= g * g * (1 - 1e-9):
                return None
            return X, Y, rho

        hi = 1.0
        got = solve_xy(hi)
        doublings = 0
        while got is None and doublings < 40:
            hi *= 2.0
            doublings += 1
            got = solve_xy(hi)
        if got is None:
            raise EvalError("hinfsyn: برای هیچ gammaای جواب پایدارساز "
                            "یافت نشد؛ پایدارپذیری (A,B2) و آشکارپذیری "
                            "(C2,A) را بررسی کنید")
        lo = hi / 2.0
        if solve_xy(lo) is not None:
            # optimum below hi/2: walk down until infeasible
            while solve_xy(lo) is not None and lo > 1e-12:
                hi = lo
                lo /= 2.0
        for _ in range(60):
            mid = (lo + hi) / 2.0
            if solve_xy(mid) is not None:
                hi = mid
            else:
                lo = mid
            if hi - lo < 1e-9 * max(1.0, hi):
                break
        gamma = hi * (1 + 1e-6) + 1e-9
        X, Y, rho = solve_xy(gamma)
        F = -np.linalg.solve(R1, B2.T @ X + D12.T @ C1)
        L = -np.linalg.solve(R2.T, (Y @ C2.T + B1 @ D21.T).T).T
        Z = np.linalg.inv(np.eye(n) - Y @ X / gamma ** 2)
        AK = (A + B1 @ B1.T @ X / gamma ** 2 + B2 @ F
              + Z @ L @ (C2 + D21 @ B1.T @ X / gamma ** 2))
        BK = -Z @ L
        CK = F
        DK = np.zeros((nu, ny))
        Acl = np.block([[A, B2 @ CK], [BK @ C2, AK]])
        cl_poles = np.linalg.eigvals(Acl)
        if np.max(cl_poles.real) >= 0:
            raise EvalError("hinfsyn: حلقهٔ بسته پایدار نشد")
        kfields = ["A", "B", "C", "D"]
        K = StructArray(kfields, [[{"A": AK, "B": BK, "C": CK,
                                    "D": DK}]])
        fields = ["gamma", "rhoXY", "maxPoleReal", "X", "Y", "F", "L"]
        row = {"gamma": np.array([[gamma]]),
               "rhoXY": np.array([[rho]]),
               "maxPoleReal": np.array([[np.max(cl_poles.real)]]),
               "X": X, "Y": Y, "F": F, "L": L}
        info = StructArray(fields, [[row]])
        return multi_out(it, [K, np.array([[gamma]]), info])

    return {"hinfsyn": (
        hinfsyn,
        "[K, gamma, info] = hinfsyn(A, B1, B2, C1, C2, D12, D21)\n"
        "سنتز H∞ تمام‌مرتبه با روش دو ریکاتی DGKF و دوبخشی روی gamma "
        "برای گیاه تعمیم‌یافتهٔ xdot=Ax+B1w+B2u و z=C1x+D12u و "
        "y=C2x+D21w؛ کنترل‌کنندهٔ پویا K با میدان‌های A و B و C و D و "
        "نرم بستهٔ gamma برگردانده می‌شود و ||Tzw||∞ از gamma کمتر است.\n"
        "مثال: [K, gamma] = hinfsyn(-1, [1 0], 1, [1; 0], 1, [0; 1], "
        "[0 1])",
        (7, 3), "کنترل و سیستم")}
