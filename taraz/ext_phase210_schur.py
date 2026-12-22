"""Phase 210: Schur / Hessenberg / balancing decompositions."""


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
                "schur یک یا دو ورودی می‌خواهد: [T, Z] = schur(A, 'complex')")
        from scipy import linalg
        A = _square(a[0], "schur")
        opt = _option(a, 1, ("real", "complex"), "schur")
        want_complex = opt == "complex" or np.iscomplexobj(A)
        try:
            T, Z = linalg.schur(A, output="complex" if want_complex
                                else "real")
        except Exception as exc:  # LAPACK non-convergence
            raise EvalError(f"schur: تجزیه همگرا نشد ({exc})") from None
        return H["multi_out"](it, [T, Z])

    def hess_fn(it, a):
        if len(a) != 1:
            raise EvalError("hess یک ورودی می‌خواهد: [H, P] = hess(A)")
        from scipy import linalg
        A = _square(a[0], "hess")
        try:
            Hm, P = linalg.hessenberg(A, calc_q=True)
        except Exception as exc:
            raise EvalError(f"hess: کاهش همگرا نشد ({exc})") from None
        return H["multi_out"](it, [Hm, P])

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

    cat = "جبر خطی"
    return {
        "schur": (schur_fn,
                  "[T, Z] = schur(A, 'complex')\n"
                  "تجزیهٔ شور A = Z*T*Z' با Z یکانی/متعامد؛ پیش‌فرض برای ماتریس "
                  "حقیقی شور حقیقی (T شبه‌بالامثلثی با بلوک‌های 2×2 برای مقادیر "
                  "ویژهٔ مزدوج) و با 'complex' شور مختلطِ کاملاً بالامثلثی است. "
                  "قطر T مقادیر ویژه‌اند.\n"
                  "مثال: [T, Z] = schur([0 -1; 1 0], 'complex');",
                  (-1, 2), cat),
        "hess": (hess_fn,
                 "[H, P] = hess(A)\n"
                 "فرم هسنبرگ بالایی A = P*H*P' با P متعامد/یکانی؛ زیر قطر "
                 "فرعی H همه صفر است و مقادیر ویژه حفظ می‌شوند.\n"
                 "مثال: [H, P] = hess([1 2 3; 4 5 6; 7 8 10]);",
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
                    "مثال: [T, Z] = schur([0 -1; 1 0]); [Uc, Tc] = rsf2csf(Z, T);",
                    (2, 2), cat),
    }
