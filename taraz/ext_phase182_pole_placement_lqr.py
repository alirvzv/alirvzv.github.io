"""Phase 182: pole placement and LQR (place, acker, lqr).

place(A, B, p)  robust multi-input pole placement (Kautsky-Nichols-van
                Dooren, via scipy.signal.place_poles); eig(A - B K) = p.
acker(A, B, p)  Ackermann's formula, single input only.
lqr(A, B, Q, R[, N])  continuous LQR: [K, S, e] with u = -K x,
                S the Riccati solution and e = eig(A - B K).
"""


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]
    multi_out = H["multi_out"]

    def mat(name, v, square=False):
        try:
            a = H["as_array"](v)
        except EvalError:
            raise EvalError(f"{name}: ورودی باید ماتریس عددی باشد")
        if not isinstance(a, np.ndarray) or a.ndim != 2 or a.size == 0:
            raise EvalError(f"{name}: ورودی باید ماتریس عددی ناتهی باشد")
        a = a.astype(complex) if np.iscomplexobj(a) else a.astype(float)
        if not np.all(np.isfinite(a)):
            raise EvalError(f"{name}: همهٔ درایه‌ها باید متناهی باشند")
        if square and a.shape[0] != a.shape[1]:
            raise EvalError(f"{name}: ماتریس باید مربعی باشد "
                            f"(اندازهٔ داده‌شده {a.shape[0]}x{a.shape[1]} است)")
        return a

    def system(name, a):
        A = mat(name, a[0], square=True)
        if np.iscomplexobj(A):
            raise EvalError(f"{name}: A باید حقیقی باشد")
        B = mat(name, a[1])
        if np.iscomplexobj(B):
            raise EvalError(f"{name}: B باید حقیقی باشد")
        if B.shape[0] != A.shape[0]:
            raise EvalError(f"{name}: B باید {A.shape[0]} سطر داشته باشد")
        return A, B

    def poles(name, v, n):
        p = mat(name, v)
        if min(p.shape) != 1:
            raise EvalError(f"{name}: قطب‌های مطلوب بردارند")
        p = p.ravel().astype(complex)
        if len(p) != n:
            raise EvalError(f"{name}: {n} قطب لازم است، نه {len(p)}")
        # conjugate symmetry: the desired characteristic polynomial
        # must have real coefficients
        coef = np.poly(p)
        if np.max(np.abs(coef.imag)) > 1e-8 * (1 + np.max(np.abs(coef))):
            raise EvalError(f"{name}: قطب‌های مختلط باید جفت مزدوج باشند")
        return p

    def ctrb(A, B):
        n = A.shape[0]
        blocks, Ak = [], np.eye(n)
        for _ in range(n):
            blocks.append(Ak @ B)
            Ak = Ak @ A
        return np.hstack(blocks)

    def check_controllable(name, A, B):
        n = A.shape[0]
        if np.linalg.matrix_rank(ctrb(A, B)) < n:
            raise EvalError(f"{name}: جفت (A,B) کنترل‌پذیر نیست؛ "
                            "قطب‌ها جابه‌جا نمی‌شوند")

    # ----------------------------------------------------------- place
    def place(it, a):
        if len(a) != 3:
            raise EvalError("place سه ورودی می‌خواهد: K = place(A, B, p)")
        A, B = system("place", a)
        n = A.shape[0]
        p = poles("place", a[2], n)
        check_controllable("place", A, B)
        # MATLAB limit: no pole multiplicity above rank(B)
        rank_b = np.linalg.matrix_rank(B)
        for z in p:
            mult = int(np.sum(np.abs(p - z) < 1e-9))
            if mult > rank_b:
                raise EvalError(
                    f"place: تکرار قطب {z:g} از رتبهٔ B ({rank_b}) "
                    "بیشتر است؛ place چنین قطبی نمی‌نشاند")
        from scipy.signal import place_poles
        try:
            res = place_poles(A, B, p)
        except Exception:
            raise EvalError("place: نشاندن قطب‌ها ممکن نشد؛ "
                            "قطب‌ها یا سیستم را بازبینی کن")
        K = np.asarray(res.gain_matrix, dtype=float)
        return np.atleast_2d(K)

    # ----------------------------------------------------------- acker
    def acker(it, a):
        if len(a) != 3:
            raise EvalError("acker سه ورودی می‌خواهد: K = acker(A, B, p)")
        A, B = system("acker", a)
        n = A.shape[0]
        if B.shape[1] != 1:
            raise EvalError("acker فقط تک‌ورودی است؛ برای چند ورودی "
                            "place را به کار ببر")
        p = poles("acker", a[2], n)
        C = ctrb(A, B)
        if np.linalg.matrix_rank(C) < n:
            raise EvalError("acker: جفت (A,B) کنترل‌پذیر نیست")
        coef = np.poly(p).real          # s^n + c1 s^(n-1) + ... + cn
        phi = np.zeros((n, n))
        Ak = np.eye(n)
        for k in range(n + 1):          # coef[n-k] multiplies A^k
            phi = phi + coef[n - k] * Ak
            Ak = Ak @ A
        e_n = np.zeros(n)
        e_n[-1] = 1.0
        try:
            row = np.linalg.solve(C.T, e_n)     # e_n' C^-1
        except np.linalg.LinAlgError:
            raise EvalError("acker: ماتریس کنترل‌پذیری تکین است")
        K = (row @ phi).reshape(1, n)
        return K

    # ------------------------------------------------------------- lqr
    def lqr(it, a):
        if not 4 <= len(a) <= 5:
            raise EvalError("lqr چهار یا پنج ورودی می‌خواهد: "
                            "[K, S, e] = lqr(A, B, Q, R, N)")
        A, B = system("lqr", a)
        n, m = A.shape[0], B.shape[1]
        Q = mat("lqr", a[2], square=True)
        R = mat("lqr", a[3], square=True)
        if np.iscomplexobj(Q) or np.iscomplexobj(R):
            raise EvalError("lqr: Q و R باید حقیقی باشند")
        if Q.shape != (n, n):
            raise EvalError(f"lqr: Q باید {n}x{n} باشد")
        if R.shape != (m, m):
            raise EvalError(f"lqr: R باید {m}x{m} باشد")
        for nm, M in (("Q", Q), ("R", R)):
            if not np.allclose(M, M.T, rtol=1e-8, atol=1e-10):
                raise EvalError(f"lqr: {nm} باید متقارن باشد")
        Q = (Q + Q.T) / 2
        R = (R + R.T) / 2
        if np.min(np.linalg.eigvalsh(Q)) < -1e-10 * (1 + np.max(np.abs(Q))):
            raise EvalError("lqr: Q باید نیمه‌معین مثبت باشد")
        try:
            np.linalg.cholesky(R)
        except np.linalg.LinAlgError:
            raise EvalError("lqr: R باید معین مثبت باشد")
        N = np.zeros((n, m))
        if len(a) == 5:
            N = mat("lqr", a[4])
            if np.iscomplexobj(N) or N.shape != (n, m):
                raise EvalError(f"lqr: N باید حقیقی و {n}x{m} باشد")
        from scipy import linalg as sla
        try:
            S = sla.solve_continuous_are(A, B, Q, R, s=N)
        except sla.LinAlgError:
            raise EvalError("lqr: جواب پایدارساز یافت نشد؛ (A,B) "
                            "پایدارپذیر و (Q,A) آشکارپذیر باشد")
        S = (S + S.T) / 2
        K = np.linalg.solve(R, B.T @ S + N.T)
        e = np.linalg.eigvals(A - B @ K).reshape(-1, 1)
        order = np.lexsort((e.imag.ravel(), e.real.ravel()))
        e = e[order]
        if np.max(np.abs(e.imag)) < 1e-12:
            e = e.real
        return multi_out(it, [np.atleast_2d(K), S, np.atleast_2d(e)])

    cat = "کنترل و سیستم"
    return {
        "place": (place,
                  "K = place(A, B, p)\n"
                  "بهرهٔ بازخورد حالت K را چنان می‌یابد که مقادیر ویژهٔ "
                  "A - BK همان قطب‌های p شوند (چندورودی هم می‌شود؛ "
                  "تکرار هر قطب از رتبهٔ B بیشتر نمی‌شود).\n"
                  "مثال: K = place([0 1; 0 0], [0; 1], [-1 -2])",
                  (3, 1), cat),
        "acker": (acker,
                  "K = acker(A, B, p)\n"
                  "فرمول آکرمن برای نشاندن قطب‌های سیستم تک‌ورودی؛ "
                  "مقادیر ویژهٔ A - BK برابر p می‌شوند.\n"
                  "مثال: K = acker([0 1; 0 0], [0; 1], [-1 -2])",
                  (3, 1), cat),
        "lqr": (lqr,
                "[K, S, e] = lqr(A, B, Q, R, N)\n"
                "تنظیم‌کنندهٔ خطی درجه‌دو پیوسته: u = -Kx هزینهٔ "
                "∫(x'Qx + 2x'Nu + u'Ru)dt را کمینه می‌کند؛ S جواب "
                "ریکاتی و e مقادیر ویژهٔ حلقهٔ بسته است.\n"
                "مثال: [K, S, e] = lqr([0 1; 0 0], [0; 1], eye(2), 1)",
                (5, 3), cat),
    }
