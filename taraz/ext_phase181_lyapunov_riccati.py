"""Phase 181: Lyapunov and Riccati equations (lyap, dlyap, care, dare).

Continuous Lyapunov  A X + X A' + Q = 0            (lyap)
Generalized Sylvester A X + X B + C = 0             (lyap with 3 inputs)
Discrete Lyapunov    A X A' - X + Q = 0             (dlyap)
Generalized discrete A X B' - X + C = 0             (dlyap with 3 inputs)
Continuous Riccati   A'X + XA - (XB+N) R^-1 (B'X+N') + Q = 0   (care)
Discrete Riccati     A'XA - X - (A'XB+N)(R+B'XB)^-1(B'XA+N') + Q = 0 (dare)
care/dare also accept the descriptor form with E (A'XE + E'XA - ... + Q = 0).
Algorithms: scipy.linalg Bartels-Stewart / doubling / QZ-based ARE solvers;
the generalized Sylvester forms go through the Kronecker linear system,
which is exact and adequate for the dense sizes this interpreter targets.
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

    def real_out(x):
        x = np.asarray(x)
        if np.iscomplexobj(x) and np.max(np.abs(x.imag)) < 1e-10 * (
                1.0 + np.max(np.abs(x.real))):
            x = x.real
        return np.atleast_2d(x)

    def sym(name, q, n):
        if q.shape != (n, n):
            raise EvalError(f"{name}: Q باید {n}x{n} باشد")
        if not np.allclose(q, q.conj().T, rtol=1e-8, atol=1e-10):
            raise EvalError(f"{name}: Q باید متقارن (هرمیتی) باشد")
        return (q + q.conj().T) / 2

    # ------------------------------------------------------------ lyap
    def lyap(it, a):
        from scipy import linalg as sla
        if len(a) == 2:
            A = mat("lyap", a[0], square=True)
            Q = mat("lyap", a[1], square=True)
            if Q.shape != A.shape:
                raise EvalError("lyap: A و Q باید هم‌اندازه باشند")
            # scipy solves A X + X A^H = Q_scipy, MATLAB: A X + X A' = -Q
            try:
                X = sla.solve_continuous_lyapunov(A, -Q)
            except sla.LinAlgError:
                raise EvalError("lyap: معادله جواب یکتا ندارد؛ "
                                "مقادیر ویژهٔ A با منفیِ خودشان مشترک‌اند")
            return real_out(X)
        if len(a) == 3:
            A = mat("lyap", a[0], square=True)
            B = mat("lyap", a[1], square=True)
            C = mat("lyap", a[2])
            n, m = A.shape[0], B.shape[0]
            if C.shape != (n, m):
                raise EvalError(f"lyap: C باید {n}x{m} باشد")
            # vec(A X + X B) = (I (x) A + B' (x) I) vec(X) = -vec(C)
            K = np.kron(np.eye(m), A) + np.kron(B.T, np.eye(n))
            try:
                x = np.linalg.solve(K, -C.ravel(order="F"))
            except np.linalg.LinAlgError:
                raise EvalError("lyap: معادلهٔ سیلوستر جواب یکتا ندارد؛ "
                                "A و ‎-B‎ مقدار ویژهٔ مشترک دارند")
            return real_out(x.reshape((n, m), order="F"))
        raise EvalError("lyap دو یا سه ورودی می‌خواهد: X = lyap(A, Q) "
                        "یا X = lyap(A, B, C)")

    # ----------------------------------------------------------- dlyap
    def dlyap(it, a):
        from scipy import linalg as sla
        if len(a) == 2:
            A = mat("dlyap", a[0], square=True)
            Q = mat("dlyap", a[1], square=True)
            if Q.shape != A.shape:
                raise EvalError("dlyap: A و Q باید هم‌اندازه باشند")
            try:
                X = sla.solve_discrete_lyapunov(A, Q)
            except sla.LinAlgError:
                raise EvalError("dlyap: معادله جواب یکتا ندارد؛ حاصل‌ضرب "
                                "دو مقدار ویژهٔ A برابر 1 است")
            return real_out(X)
        if len(a) == 3:
            A = mat("dlyap", a[0], square=True)
            B = mat("dlyap", a[1], square=True)
            C = mat("dlyap", a[2])
            n, m = A.shape[0], B.shape[0]
            if C.shape != (n, m):
                raise EvalError(f"dlyap: C باید {n}x{m} باشد")
            # vec(A X B' - X) = (conj(B) (x) A - I) vec(X) = -vec(C)
            K = np.kron(B.conj(), A) - np.eye(n * m)
            try:
                x = np.linalg.solve(K, -C.ravel(order="F"))
            except np.linalg.LinAlgError:
                raise EvalError("dlyap: معادله جواب یکتا ندارد؛ حاصل‌ضرب "
                                "مقدار ویژه‌ای از A در مزدوج مقدار "
                                "ویژه‌ای از B برابر 1 است")
            return real_out(x.reshape((n, m), order="F"))
        raise EvalError("dlyap دو یا سه ورودی می‌خواهد: X = dlyap(A, Q) "
                        "یا X = dlyap(A, B, C)")

    # ------------------------------------------------------ care / dare
    def riccati(name, continuous):
        def run(it, a):
            from scipy import linalg as sla
            if not 3 <= len(a) <= 6:
                raise EvalError(
                    f"{name} سه تا شش ورودی می‌خواهد: "
                    f"[X, L, G] = {name}(A, B, Q, R, N, E)")
            A = mat(name, a[0], square=True)
            B = mat(name, a[1])
            n = A.shape[0]
            if B.shape[0] != n:
                raise EvalError(f"{name}: B باید {n} سطر داشته باشد")
            m = B.shape[1]
            Q = sym(name, mat(name, a[2], square=True), n)
            R = np.eye(m)
            if len(a) >= 4 and not _is_empty(a[3]):
                R = mat(name, a[3], square=True)
                if R.shape != (m, m):
                    raise EvalError(f"{name}: R باید {m}x{m} باشد")
                if not np.allclose(R, R.conj().T, rtol=1e-8, atol=1e-10):
                    raise EvalError(f"{name}: R باید متقارن باشد")
                R = (R + R.conj().T) / 2
            N = np.zeros((n, m), dtype=np.result_type(A, B, Q, R))
            if len(a) >= 5 and not _is_empty(a[4]):
                N = mat(name, a[4])
                if N.shape != (n, m):
                    raise EvalError(f"{name}: N باید {n}x{m} باشد")
            E = None
            if len(a) >= 6 and not _is_empty(a[5]):
                E = mat(name, a[5], square=True)
                if E.shape != (n, n):
                    raise EvalError(f"{name}: E باید {n}x{n} باشد")
            # R must be positive definite for a stabilizing solution
            try:
                np.linalg.cholesky(np.asarray(R, dtype=float)
                                   if not np.iscomplexobj(R) else R)
            except np.linalg.LinAlgError:
                raise EvalError(f"{name}: R باید معین مثبت باشد")
            solver = (sla.solve_continuous_are if continuous
                      else sla.solve_discrete_are)
            try:
                X = solver(A, B, Q, R, e=E, s=N)
            except sla.LinAlgError:
                raise EvalError(
                    f"{name}: جواب پایدارساز یافت نشد؛ جفت (A,B) "
                    "پایدارپذیر و (Q,A) آشکارپذیر باشد")
            X = (X + X.conj().T) / 2
            if continuous:
                # G = R^-1 (B'X + N') with E=I; descriptor: B'X as well
                XE = X if E is None else X @ E
                G = np.linalg.solve(R, B.conj().T @ XE + N.conj().T)
                Acl = A - B @ G
                if E is None:
                    L = np.linalg.eigvals(Acl)
                else:
                    L = sla.eigvals(Acl, E)
            else:
                G = np.linalg.solve(R + B.conj().T @ X @ B,
                                    B.conj().T @ X @ A + N.conj().T)
                Acl = A - B @ G
                if E is None:
                    L = np.linalg.eigvals(Acl)
                else:
                    L = sla.eigvals(Acl, E)
            L = np.asarray(L).reshape(-1, 1)
            if np.all(np.isfinite(L)):
                order = np.lexsort((L.imag.ravel(), L.real.ravel()))
                L = L[order]
            return multi_out(it, [real_out(X), real_out(L), real_out(G)])
        return run

    def _is_empty(v):
        try:
            arr = H["as_array"](v)
        except EvalError:
            return False
        return isinstance(arr, np.ndarray) and arr.size == 0

    cat = "کنترل و سیستم"
    return {
        "lyap": (lyap,
                 "X = lyap(A, Q)  |  X = lyap(A, B, C)\n"
                 "معادلهٔ لیاپانوف پیوستهٔ AX + XA' + Q = 0 را حل می‌کند؛ "
                 "با سه ورودی معادلهٔ سیلوستر AX + XB + C = 0 حل می‌شود.\n"
                 "مثال: X = lyap([-1 0; 0 -2], eye(2))",
                 (3, 1), cat),
        "dlyap": (dlyap,
                  "X = dlyap(A, Q)  |  X = dlyap(A, B, C)\n"
                  "معادلهٔ لیاپانوف گسستهٔ AXA' - X + Q = 0 را حل می‌کند؛ "
                  "با سه ورودی AXB' - X + C = 0 حل می‌شود.\n"
                  "مثال: X = dlyap([0.5 0; 0 0.25], eye(2))",
                  (3, 1), cat),
        "care": (riccati("care", True),
                 "[X, L, G] = care(A, B, Q, R, N, E)\n"
                 "معادلهٔ ریکاتی جبری پیوسته را حل می‌کند؛ X جواب "
                 "پایدارساز، L مقادیر ویژهٔ حلقهٔ بسته و G بهرهٔ "
                 "R^-1(B'X + N') است. R پیش‌فرض I و N و E اختیاری‌اند.\n"
                 "مثال: [X, L, G] = care([0 1; 0 0], [0; 1], eye(2), 1)",
                 (6, 3), cat),
        "dare": (riccati("dare", False),
                 "[X, L, G] = dare(A, B, Q, R, N, E)\n"
                 "معادلهٔ ریکاتی جبری گسسته را حل می‌کند؛ X جواب "
                 "پایدارساز، L مقادیر ویژهٔ حلقهٔ بسته و G بهرهٔ "
                 "(R + B'XB)^-1(B'XA + N') است. R پیش‌فرض I است.\n"
                 "مثال: [X, L, G] = dare([1 1; 0 1], [0; 1], eye(2), 1)",
                 (6, 3), cat),
    }
