"""Phase 314: lqg and dlqr.

lqr (continuous, phase 182) and kalman (core) exist; the
separation-principle combination and the discrete regulator
were missing. lqg solves both continuous Riccati equations
(control Q,R and estimation Qn,Rn) and returns the regulator
gain K, estimator gain L and the controller matrices
xhat' = (A-BK-LC) xhat + L y, u = -K xhat. dlqr is the
discrete-time regulator via the discrete Riccati equation.
"""
from scipy.linalg import (solve_continuous_are,
                          solve_discrete_are)


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]

    def err(msg):
        raise EvalError(msg)

    def mat(name, v, what):
        arr = H["as_array"](v)
        if isinstance(arr, str) or arr.ndim != 2 \
                or arr.size == 0:
            err(f"{name}: {what} ماتریس عددی ناتهی است")
        if np.iscomplexobj(arr) or not np.all(np.isfinite(arr)):
            err(f"{name}: {what} حقیقی و متناهی است")
        return arr.astype(float)

    def sym(name, M, what, strict=False):
        if M.shape[0] != M.shape[1]:
            err(f"{name}: {what} مربعی است")
        if np.max(np.abs(M - M.T)) > 1e-9 * (1 + np.max(
                np.abs(M))):
            err(f"{name}: {what} متقارن است")
        ev = np.linalg.eigvalsh((M + M.T) / 2)
        if strict and np.min(ev) <= 0:
            err(f"{name}: {what} معین مثبت است")
        if not strict and np.min(ev) < -1e-9 * (
                1 + np.max(np.abs(ev))):
            err(f"{name}: {what} نیمه‌معین مثبت است")

    def system(name, A, B):
        if A.shape[0] != A.shape[1]:
            err(f"{name}: A مربعی است")
        if B.shape[0] != A.shape[0]:
            err(f"{name}: B باید {A.shape[0]} سطر داشته باشد")
        return A.shape[0]

    def dlqr(it, a):
        if len(a) not in (4, 5):
            err("dlqr چهار یا پنج ورودی می‌خواهد: "
                "[K, S, e] = dlqr(A, B, Q, R) یا با N")
        A = mat("dlqr", a[0], "A")
        B = mat("dlqr", a[1], "B")
        n = system("dlqr", A, B)
        m = B.shape[1]
        Q = mat("dlqr", a[2], "Q")
        R = mat("dlqr", a[3], "R")
        if Q.shape != (n, n):
            err(f"dlqr: Q ماتریس {n}x{n} است")
        if R.shape != (m, m):
            err(f"dlqr: R ماتریس {m}x{m} است")
        sym("dlqr", Q, "Q")
        sym("dlqr", R, "R", strict=True)
        N = np.zeros((n, m))
        if len(a) == 5:
            N = mat("dlqr", a[4], "N")
            if N.shape != (n, m):
                err(f"dlqr: N ماتریس {n}x{m} است")
        # Controllability check.
        blocks, Ak = [], np.eye(n)
        for _ in range(n):
            blocks.append(Ak @ B)
            Ak = Ak @ A
        if np.linalg.matrix_rank(np.hstack(blocks)) < n:
            err("dlqr: جفت (A,B) کنترل‌پذیر نیست")
        # Eliminate the cross term: u = v - R^-1 N' x shifts
        # A and Q (standard completion of squares).
        try:
            Rinv_Nt = np.linalg.solve(R, N.T)
        except np.linalg.LinAlgError:
            err("dlqr: R تکین است")
        A2 = A - B @ Rinv_Nt
        Q2 = Q - N @ Rinv_Nt
        Q2 = (Q2 + Q2.T) / 2
        try:
            S = solve_discrete_are(A2, B, Q2, R)
        except (ValueError, np.linalg.LinAlgError) as exc:
            err(f"dlqr: معادلهٔ ریکاتی گسسته حل نشد ({exc})")
        S = (S + S.T) / 2
        K = np.linalg.solve(R + B.T @ S @ B,
                            B.T @ S @ A + N.T)
        e = np.linalg.eigvals(A - B @ K)
        return H["multi_out"](it, [K, S, e.reshape(-1, 1)])

    def lqg(it, a):
        if len(a) != 7:
            err("lqg هفت ورودی می‌خواهد: "
                "[K, L, Ac, Bc, Cc] = lqg(A, B, C, Q, R, "
                "Qn, Rn)")
        A = mat("lqg", a[0], "A")
        B = mat("lqg", a[1], "B")
        n = system("lqg", A, B)
        m = B.shape[1]
        C = mat("lqg", a[2], "C")
        if C.shape[1] != n:
            err(f"lqg: C باید {n} ستون داشته باشد")
        p = C.shape[0]
        Q = mat("lqg", a[3], "Q")
        R = mat("lqg", a[4], "R")
        Qn = mat("lqg", a[5], "Qn")
        Rn = mat("lqg", a[6], "Rn")
        for M, shape, what in ((Q, (n, n), "Q"),
                               (R, (m, m), "R"),
                               (Qn, (n, n), "Qn"),
                               (Rn, (p, p), "Rn")):
            if M.shape != shape:
                err(f"lqg: {what} ماتریس {shape[0]}x"
                    f"{shape[1]} است")
        sym("lqg", Q, "Q")
        sym("lqg", R, "R", strict=True)
        sym("lqg", Qn, "Qn")
        sym("lqg", Rn, "Rn", strict=True)
        # Controllability / observability.
        blocks, Ak = [], np.eye(n)
        for _ in range(n):
            blocks.append(Ak @ B)
            Ak = Ak @ A
        if np.linalg.matrix_rank(np.hstack(blocks)) < n:
            err("lqg: جفت (A,B) کنترل‌پذیر نیست")
        blocks, Ak = [], np.eye(n)
        for _ in range(n):
            blocks.append(C @ Ak)
            Ak = Ak @ A
        if np.linalg.matrix_rank(np.vstack(blocks)) < n:
            err("lqg: جفت (A,C) مشاهده‌پذیر نیست")
        try:
            S = solve_continuous_are(A, B, Q, R)
            P = solve_continuous_are(A.T, C.T, Qn, Rn)
        except (ValueError, np.linalg.LinAlgError) as exc:
            err(f"lqg: معادلهٔ ریکاتی حل نشد ({exc})")
        K = np.linalg.solve(R, B.T @ S)
        L = np.linalg.solve(Rn.T, (P @ C.T).T).T
        Ac = A - B @ K - L @ C
        Bc = L
        Cc = -K
        return H["multi_out"](it, [K, L, Ac, Bc, Cc])

    cat = "کنترل و سیستم"
    return {
        "lqg": (lqg,
                "[K, L, Ac, Bc, Cc] = lqg(A, B, C, Q, R, "
                "Qn, Rn)\n"
                "رگولاتور درجه‌دو گاوسی با اصل جداسازی: K از "
                "ریکاتی کنترل (Q و R) و L از ریکاتی برآورد "
                "(Qn و Rn)؛ کنترل‌گر xhat'=(A-B*K-L*C)xhat+L*y "
                "و u=-K*xhat است و قطب‌های حلقهٔ بسته اجتماع "
                "قطب‌های A-B*K و A-L*C اند.\n"
                "مثال: [K, L, Ac, Bc, Cc] = lqg(0, 1, 1, 1, "
                "1, 1, 1)",
                (-1, 5), cat),
        "dlqr": (dlqr,
                 "[K, S, e] = dlqr(A, B, Q, R)  یا  "
                 "dlqr(A, B, Q, R, N)\n"
                 "رگولاتور درجه‌دو خطی گسسته: u=-K*x هزینهٔ "
                 "مجموع x'Qx+u'Ru+2x'Nu را کمینه می‌کند؛ S "
                 "حل ریکاتی گسسته و e قطب‌های A-B*K درون "
                 "دایرهٔ واحدند.\n"
                 "مثال: [K, S, e] = dlqr(1, 1, 1, 1)",
                 (-1, 3), cat),
    }
