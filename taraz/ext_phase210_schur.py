"""Phase 210: Schur / Hessenberg / balancing decompositions.

Plan-2 step 36: two-output order corrected to MATLAB ([U, T] =
schur(A), [P, H] = hess(A); single output stays T / H) and the
missing documented forms orth / null / qz / rcond added.
"""


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]

    def _square(v, fname):
        a = H["as_array"](v)
        if not isinstance(a, np.ndarray) or a.ndim != 2 \
                or a.shape[0] != a.shape[1] or a.size == 0:
            raise EvalError(f"{fname}: ماتریس مربعی ناتهی لازم است")
        a = np.asarray(a, dtype=complex) if np.iscomplexobj(a) \
            else np.asarray(a, dtype=float)
        if not np.all(np.isfinite(a)):
            raise EvalError(f"{fname}: ماتریس نباید NaN یا Inf داشته باشد")
        return a

    def _option(a, idx, allowed, fname):
        if len(a) <= idx:
            return None
        opt = H["text_of"](a[idx])
        if opt is None or opt.strip().lower() not in allowed:
            raise EvalError(
                f"{fname}: گزینه یکی از "
                + " و ".join(f"'{o}'" for o in allowed) + " است")
        return opt.strip().lower()

    def schur_fn(it, a):
        if not 1 <= len(a) <= 2:
            raise EvalError(
                "schur یک یا دو ورودی می‌خواهد: [U, T] = schur(A, 'complex')")
        from scipy import linalg
        A = _square(a[0], "schur")
        opt = _option(a, 1, ("real", "complex"), "schur")
        want_complex = opt == "complex" or np.iscomplexobj(A)
        try:
            T, Z = linalg.schur(A, output="complex" if want_complex
                                else "real")
        except Exception as exc:  # LAPACK non-convergence
            raise EvalError(f"schur: تجزیه همگرا نشد ({exc})") from None
        requested = it._nout_stack[-1] if getattr(
            it, "_nout_stack", None) else 1
        if requested <= 1:
            return T
        return H["multi_out"](it, [Z, T])

    def hess_fn(it, a):
        if len(a) != 1:
            raise EvalError("hess یک ورودی می‌خواهد: [P, H] = hess(A)")
        from scipy import linalg
        A = _square(a[0], "hess")
        try:
            Hm, P = linalg.hessenberg(A, calc_q=True)
        except Exception as exc:
            raise EvalError(f"hess: کاهش همگرا نشد ({exc})") from None
        requested = it._nout_stack[-1] if getattr(
            it, "_nout_stack", None) else 1
        if requested <= 1:
            return Hm
        return H["multi_out"](it, [P, Hm])

    def balance_fn(it, a):
        if not 1 <= len(a) <= 2:
            raise EvalError(
                "balance یک یا دو ورودی می‌خواهد: "
                "[T, B] = balance(A, 'noperm')")
        from scipy.linalg import lapack
        A = _square(a[0], "balance")
        opt = _option(a, 1, ("noperm",), "balance")
        permute = 0 if opt == "noperm" else 1
        n = A.shape[0]
        if np.iscomplexobj(A):
            B, ilo, ihi, scale, info = lapack.zgebal(
                A, permute=permute, scale=1)
        else:
            B, ilo, ihi, scale, info = lapack.dgebal(
                A, permute=permute, scale=1)
        if info != 0:
            raise EvalError("balance: متعادل‌سازی LAPACK ناتمام ماند")
        # LAPACK encodes the permutation in scale outside [ilo, ihi]
        # (0-based here): scale[i] is the 1-based index swapped with i.
        order = list(range(n))
        for i in range(n):
            if i < ilo or i > ihi:
                j = int(scale[i]) - 1
                order[i], order[j] = order[j], order[i]
        factors = np.ones(n)
        for i in range(n):
            if ilo <= i <= ihi:
                factors[i] = scale[i]
        P = np.zeros((n, n))
        for col, row in enumerate(order):
            P[row, col] = 1.0
        T = P @ np.diag(factors)
        if np.iscomplexobj(A):
            T = T.astype(complex)
        # Guard the encoding: B must equal T^{-1} A T.
        if not np.allclose(np.linalg.solve(T, A @ T), B,
                           rtol=1e-8, atol=1e-10):
            raise EvalError("balance: بازسازی تبدیل متعادل‌سازی ناسازگار شد")
        requested = it._nout_stack[-1] if getattr(
            it, "_nout_stack", None) else 1
        if requested <= 1:
            return B
        return H["multi_out"](it, [T, B])

    def rsf2csf_fn(it, a):
        if len(a) != 2:
            raise EvalError(
                "rsf2csf دو ورودی می‌خواهد: [Uc, Tc] = rsf2csf(U, T)")
        from scipy import linalg
        U = _square(a[0], "rsf2csf")
        T = _square(a[1], "rsf2csf")
        if U.shape != T.shape:
            raise EvalError("rsf2csf: U و T باید هم‌اندازه باشند")
        if np.iscomplexobj(U) or np.iscomplexobj(T):
            raise EvalError(
                "rsf2csf: ورودی‌ها تجزیهٔ شور حقیقی‌اند و باید حقیقی باشند")
        # T must be quasi-upper-triangular (blocks of size at most 2).
        n = T.shape[0]
        for i in range(2, n):
            if np.any(np.abs(T[i, :i - 1]) > 1e-10):
                raise EvalError(
                    "rsf2csf: T شبه‌بالامثلثی نیست؛ خروجی schur حقیقی لازم است")
        try:
            # scipy takes (T, Z) and returns (T, Z); MATLAB is (U, T).
            Tc, Uc = linalg.rsf2csf(T, U)
        except Exception as exc:
            raise EvalError(f"rsf2csf: تبدیل ناتمام ماند ({exc})") from None
        return H["multi_out"](it, [Uc, Tc])

    def _matrix(v, fname):
        a = H["as_array"](v)
        if not isinstance(a, np.ndarray) or a.ndim != 2:
            raise EvalError(f"{fname}: ماتریس دوبعدی لازم است")
        a = np.asarray(a, dtype=complex) if np.iscomplexobj(a) \
            else np.asarray(a, dtype=float)
        if a.size and not np.all(np.isfinite(a)):
            raise EvalError(f"{fname}: ماتریس نباید NaN یا Inf داشته باشد")
        return a

    def _tol_arg(a, idx, A, fname):
        # MATLAB default (R2022a): max(size(A)) * eps(norm(A)).
        if len(a) <= idx:
            smax = np.linalg.svd(A, compute_uv=False)
            top = float(smax[0]) if smax.size else 0.0
            return max(A.shape) * np.finfo(float).eps * top
        v = H["as_array"](a[idx])
        if not isinstance(v, np.ndarray) or v.size != 1 \
                or np.iscomplexobj(v):
            raise EvalError(f"{fname}: tol اسکالر حقیقی نامنفی است")
        tol = float(np.asarray(v, dtype=float).ravel()[0])
        if not np.isfinite(tol) or tol < 0:
            raise EvalError(f"{fname}: tol اسکالر حقیقی نامنفی است")
        return tol

    def orth_fn(it, a):
        if not 1 <= len(a) <= 2:
            raise EvalError("orth یک یا دو ورودی می‌خواهد: Q = orth(A, tol)")
        A = _matrix(a[0], "orth")
        tol = _tol_arg(a, 1, A, "orth")
        if A.size == 0:
            return np.zeros((A.shape[0], 0), dtype=A.dtype)
        U, s, _ = np.linalg.svd(A, full_matrices=False)
        return U[:, s > tol]

    def null_fn(it, a):
        if not 1 <= len(a) <= 2:
            raise EvalError(
                "null یک یا دو ورودی می‌خواهد: Z = null(A, tol) یا "
                "Z = null(A, 'r')")
        A = _matrix(a[0], "null")
        m, n = A.shape
        if len(a) == 2 and H["text_of"](a[1]) is not None:
            if H["text_of"](a[1]).strip().lower() != "r":
                raise EvalError(
                    "null: ورودی دوم tol یا 'r' (پایهٔ گویا) است")
            # Rational basis from the reduced row echelon form:
            # free variables get identity rows, pivots get -R(:, free).
            R = A.astype(complex) if np.iscomplexobj(A) \
                else A.astype(float)
            scale = np.max(np.abs(R)) if R.size else 0.0
            tol = max(m, n) * np.finfo(float).eps * float(scale)
            pivots = []
            row = 0
            for col in range(n):
                if row >= m:
                    break
                piv = row + int(np.argmax(np.abs(R[row:, col])))
                if abs(R[piv, col]) <= tol:
                    continue
                R[[row, piv]] = R[[piv, row]]
                R[row] = R[row] / R[row, col]
                for r2 in range(m):
                    if r2 != row and R[r2, col] != 0:
                        R[r2] = R[r2] - R[r2, col] * R[row]
                pivots.append(col)
                row += 1
            free = [c for c in range(n) if c not in pivots]
            Z = np.zeros((n, len(free)), dtype=R.dtype)
            for j, f in enumerate(free):
                Z[f, j] = 1.0
                for i, pc in enumerate(pivots):
                    Z[pc, j] = -R[i, f]
            return Z
        tol = _tol_arg(a, 1, A, "null")
        if n == 0:
            return np.zeros((0, 0), dtype=A.dtype)
        _, s, Vh = np.linalg.svd(A, full_matrices=True)
        rank = int(np.sum(s > tol))
        return Vh[rank:].conj().T

    def rcond_fn(it, a):
        if len(a) != 1:
            raise EvalError("rcond یک ورودی می‌خواهد: c = rcond(A)")
        A = _square(a[0], "rcond")
        scale = float(np.max(np.abs(A)))
        if scale == 0.0:
            return np.array([[0.0]])
        # rcond is invariant under scalar scaling; scaling first keeps
        # diag([1e200 1e200]) from overflowing the 1-norms to NaN.
        B = A / scale
        try:
            Binv = np.linalg.solve(B, np.eye(B.shape[0], dtype=B.dtype))
        except np.linalg.LinAlgError:
            return np.array([[0.0]])
        cond1 = (np.max(np.sum(np.abs(B), axis=0))
                 * np.max(np.sum(np.abs(Binv), axis=0)))
        if not np.isfinite(cond1) or cond1 == 0:
            return np.array([[0.0]])
        return np.array([[1.0 / float(cond1)]])

    def qz_fn(it, a):
        if not 2 <= len(a) <= 3:
            raise EvalError(
                "qz دو یا سه ورودی می‌خواهد: "
                "[AA, BB, Q, Z, V, W] = qz(A, B, 'complex')")
        from scipy import linalg
        A = _square(a[0], "qz")
        B = _square(a[1], "qz")
        if A.shape != B.shape:
            raise EvalError("qz: A و B باید هم‌اندازه باشند")
        opt = _option(a, 2, ("real", "complex"), "qz")
        want_complex = opt == "complex" or np.iscomplexobj(A) \
            or np.iscomplexobj(B)
        try:
            AA, BB, Qs, Z = linalg.qz(
                A, B, output="complex" if want_complex else "real")
        except Exception as exc:
            raise EvalError(f"qz: تجزیه همگرا نشد ({exc})") from None
        # scipy: A = Qs AA Z'; MATLAB: Q A Z = AA, so Q = Qs'.
        Q = Qs.conj().T
        requested = it._nout_stack[-1] if getattr(
            it, "_nout_stack", None) else 1
        if requested <= 4:
            return H["multi_out"](it, [AA, BB, Q, Z])
        # Generalized eigenvectors, columns matched to the AA/BB
        # diagonal order (2x2 real blocks give conjugate pairs).
        n = A.shape[0]
        lam = np.empty(n, dtype=complex)
        i = 0
        while i < n:
            if i + 1 < n and abs(AA[i + 1, i]) > 0:
                blk_a = AA[i:i + 2, i:i + 2].astype(complex)
                blk_b = BB[i:i + 2, i:i + 2].astype(complex)
                # det(blk_a - lam blk_b) = 0, quadratic in lam
                c2 = np.linalg.det(blk_b)
                c0 = np.linalg.det(blk_a)
                c1 = -(blk_a[0, 0] * blk_b[1, 1]
                       + blk_a[1, 1] * blk_b[0, 0]
                       - blk_a[0, 1] * blk_b[1, 0]
                       - blk_a[1, 0] * blk_b[0, 1])
                disc = np.sqrt(c1 * c1 - 4 * c2 * c0)
                lam[i] = (-c1 + disc) / (2 * c2) if c2 != 0 else np.inf
                lam[i + 1] = (-c1 - disc) / (2 * c2) if c2 != 0 else np.inf
                i += 2
            else:
                lam[i] = AA[i, i] / BB[i, i] if BB[i, i] != 0 else np.inf
                i += 1
        try:
            w, vl, vr = linalg.eig(A, B, left=True, right=True)
        except Exception as exc:
            raise EvalError(
                f"qz: بردارهای ویژهٔ تعمیم‌یافته همگرا نشد ({exc})"
            ) from None
        used = [False] * n
        V = np.empty((n, n), dtype=complex)
        W = np.empty((n, n), dtype=complex)
        for j in range(n):
            best, best_d = None, None
            for k in range(n):
                if used[k]:
                    continue
                if np.isinf(lam[j]) or np.isinf(w[k]):
                    d = 0.0 if (np.isinf(lam[j]) and np.isinf(w[k])) \
                        else np.inf
                else:
                    d = abs(w[k] - lam[j]) / (1.0 + abs(lam[j]))
                if best_d is None or d < best_d:
                    best, best_d = k, d
            used[best] = True
            V[:, j] = vr[:, best]
            W[:, j] = vl[:, best]
        if not want_complex and np.allclose(V.imag, 0) \
                and np.allclose(W.imag, 0):
            V, W = V.real, W.real
        return H["multi_out"](it, [AA, BB, Q, Z, V, W])

    cat = "جبر خطی"
    return {
        "schur": (schur_fn,
                  "[U, T] = schur(A, 'complex')\n"
                  "تجزیهٔ شور A = U*T*U' با U یکانی/متعامد؛ پیش‌فرض برای ماتریس "
                  "حقیقی شور حقیقی (T شبه‌بالامثلثی با بلوک‌های 2×2 برای مقادیر "
                  "ویژهٔ مزدوج) و با 'complex' شور مختلطِ کاملاً بالامثلثی است. "
                  "قطر T مقادیر ویژه‌اند و خروجی تک‌تایی خود T است.\n"
                  "مثال: [U, T] = schur([0 -1; 1 0], 'complex');",
                  (-1, 2), cat),
        "hess": (hess_fn,
                 "[P, H] = hess(A)\n"
                 "فرم هسنبرگ بالایی A = P*H*P' با P متعامد/یکانی؛ زیر قطر "
                 "فرعی H همه صفر است و مقادیر ویژه حفظ می‌شوند. خروجی "
                 "تک‌تایی خود H است.\n"
                 "مثال: [P, H] = hess([1 2 3; 4 5 6; 7 8 10]);",
                 (1, 2), cat),
        "balance": (balance_fn,
                    "[T, B] = balance(A, 'noperm')\n"
                    "متعادل‌سازی ماتریس برای پایداری عددی مقادیر ویژه: "
                    "B = T^{-1}*A*T با جایگشت و مقیاس توانیِ دو؛ گزینهٔ "
                    "'noperm' جایگشت را خاموش و فقط مقیاس می‌کند. خروجی تک‌تایی B است.\n"
                    "مثال: [T, B] = balance([1 1000; 0.001 2]);",
                    (-1, 2), cat),
        "rsf2csf": (rsf2csf_fn,
                    "[Uc, Tc] = rsf2csf(U, T)\n"
                    "تبدیل تجزیهٔ شور حقیقی (U و T شبه‌بالامثلثی) به شور مختلط "
                    "کاملاً بالامثلثی؛ حاصل‌ضرب Uc*Tc*Uc' همان ماتریس نخست است.\n"
                    "مثال: [U, T] = schur([0 -1; 1 0]); [Uc, Tc] = rsf2csf(U, T);",
                    (2, 2), cat),
        "orth": (orth_fn,
                 "Q = orth(A, tol)\n"
                 "پایهٔ متعامد یکه برای فضای ستونی A از SVD؛ شمار ستون‌ها "
                 "رتبهٔ A است و مقدارهای تکین کوچک‌تر یا برابر tol صفر "
                 "شمرده می‌شوند (پیش‌فرض max(size(A))*eps(norm(A))).\n"
                 "مثال: Q = orth([1 2; 2 4; 3 6]);",
                 (-1, 1), cat),
        "null": (null_fn,
                 "Z = null(A, tol)  یا  Z = null(A, 'r')\n"
                 "پایهٔ فضای پوچ A با A*Z = 0؛ پیش‌فرض پایهٔ متعامد یکه "
                 "از SVD و با 'r' پایهٔ گویای فرم پلکانی کاهش‌یافته است. "
                 "tol آستانهٔ مقدار تکین است.\n"
                 "مثال: Z = null([1 1], 'r');",
                 (-1, 1), cat),
        "rcond": (rcond_fn,
                  "c = rcond(A)\n"
                  "وارون عدد وضعیت 1-نرم ماتریس مربعی؛ نزدیک صفر یعنی "
                  "تکین و برای ماتریس تکین دقیق صفر است.\n"
                  "مثال: c = rcond(diag([1 100]));",
                  (1, 1), cat),
        "qz": (qz_fn,
               "[AA, BB, Q, Z, V, W] = qz(A, B, 'complex')\n"
               "تجزیهٔ شور تعمیم‌یافته با Q*A*Z = AA و Q*B*Z = BB؛ "
               "AA و BB شبه‌بالامثلثی‌اند (با 'complex' کاملاً "
               "بالامثلثی) و مقادیر ویژهٔ تعمیم‌یافته diag(AA)./diag(BB) "
               "هستند. V و W بردارهای ویژهٔ راست و چپ‌اند.\n"
               "مثال: [AA, BB, Q, Z] = qz(diag([2 3]), eye(2));",
               (-1, 6), cat),
    }
