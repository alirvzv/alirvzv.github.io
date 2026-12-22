"""Phase 313: kalmd and estim (steady-state Kalman estimator).

kalman (core) runs the time-varying filter; the steady-state
discrete gain was missing. kalmd solves the discrete Riccati
equation for the prediction-error covariance P and returns
the predictor gain L (xhat[k+1|k] update) and corrector gain
M. estim assembles the estimator state-space matrices.
"""
from scipy.linalg import solve_discrete_are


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

    def sym_psd(name, M, what, strict=False):
        if M.shape[0] != M.shape[1]:
            err(f"{name}: {what} مربعی است")
        if np.max(np.abs(M - M.T)) > 1e-9 * (1 + np.max(
                np.abs(M))):
            err(f"{name}: {what} متقارن است")
        ev = np.linalg.eigvalsh((M + M.T) / 2)
        tol = -1e-9 * (1 + np.max(np.abs(ev)))
        if strict and np.min(ev) <= 0:
            err(f"{name}: {what} معین مثبت است")
        if not strict and np.min(ev) < tol:
            err(f"{name}: {what} نیمه‌معین مثبت است")

    def kalmd(it, a):
        if len(a) != 4:
            err("kalmd چهار ورودی می‌خواهد: "
                "[L, P, M] = kalmd(A, C, Q, R)")
        A = mat("kalmd", a[0], "A")
        if A.shape[0] != A.shape[1]:
            err("kalmd: A مربعی است")
        n = A.shape[0]
        C = mat("kalmd", a[1], "C")
        if C.shape[1] != n:
            err(f"kalmd: C باید {n} ستون داشته باشد")
        p = C.shape[0]
        Q = mat("kalmd", a[2], "Q")
        R = mat("kalmd", a[3], "R")
        if Q.shape != (n, n):
            err(f"kalmd: Q ماتریس {n}x{n} است")
        if R.shape != (p, p):
            err(f"kalmd: R ماتریس {p}x{p} است")
        sym_psd("kalmd", Q, "Q")
        sym_psd("kalmd", R, "R", strict=True)
        # Observability of (A, C) is required for a stabilising
        # solution; check the observability matrix rank.
        blocks, Ak = [], np.eye(n)
        for _ in range(n):
            blocks.append(C @ Ak)
            Ak = Ak @ A
        if np.linalg.matrix_rank(np.vstack(blocks)) < n:
            err("kalmd: جفت (A,C) مشاهده‌پذیر نیست و بهرهٔ "
                "پایای پایدارساز ندارد")
        try:
            P = solve_discrete_are(A.T, C.T, Q, R)
        except (ValueError, np.linalg.LinAlgError) as exc:
            err(f"kalmd: معادلهٔ ریکاتی گسسته حل نشد ({exc})")
        P = (P + P.T) / 2
        S = C @ P @ C.T + R
        try:
            M = np.linalg.solve(S.T, (P @ C.T).T).T
        except np.linalg.LinAlgError:
            err("kalmd: ماتریس نوآوری C*P*C'+R تکین است")
        L = A @ M
        return H["multi_out"](it, [L, P, M])

    def estim(it, a):
        if len(a) != 4:
            err("estim چهار ورودی می‌خواهد: "
                "[Ae, Be, Ce, De] = estim(A, B, C, L)")
        A = mat("estim", a[0], "A")
        if A.shape[0] != A.shape[1]:
            err("estim: A مربعی است")
        n = A.shape[0]
        B = mat("estim", a[1], "B")
        C = mat("estim", a[2], "C")
        L = mat("estim", a[3], "L")
        if B.shape[0] != n:
            err(f"estim: B باید {n} سطر داشته باشد")
        if C.shape[1] != n:
            err(f"estim: C باید {n} ستون داشته باشد")
        if L.shape != (n, C.shape[0]):
            err(f"estim: L ماتریس {n}x{C.shape[0]} است")
        # Predictor-form estimator:
        # xhat' = (A - L C) xhat + [B, L] [u; y], out = xhat.
        Ae = A - L @ C
        Be = np.hstack([B, L])
        Ce = np.eye(n)
        De = np.zeros((n, Be.shape[1]))
        return H["multi_out"](it, [Ae, Be, Ce, De])

    cat = "کنترل و سیستم"
    return {
        "kalmd": (kalmd,
                  "[L, P, M] = kalmd(A, C, Q, R)\n"
                  "بهرهٔ پایای فیلتر کالمن گسسته: P کوواریانس "
                  "خطای پیش‌بینی از معادلهٔ ریکاتی گسسته، "
                  "M=P*C'/(C*P*C'+R) بهرهٔ تصحیح و L=A*M بهرهٔ "
                  "پیش‌بینی است؛ قطب‌های A-L*C درون دایرهٔ "
                  "واحدند. Q نیمه‌معین و R معین مثبت و (A,C) "
                  "مشاهده‌پذیر لازم است.\n"
                  "مثال: [L, P, M] = kalmd(0.9, 1, 0.1, 1)",
                  (-1, 3), cat),
        "estim": (estim,
                  "[Ae, Be, Ce, De] = estim(A, B, C, L)\n"
                  "ماتریس‌های فضای حالت برآوردگر حالت با بهرهٔ "
                  "L: Ae=A-L*C و Be=[B L] (ورودی‌ها [u; y]) و "
                  "خروجی خود xhat است (Ce=I و De=0).\n"
                  "مثال: [Ae, Be, Ce, De] = estim(0.9, 1, 1, "
                  "0.3)",
                  (-1, 4), cat),
    }
