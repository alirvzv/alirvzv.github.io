"""Phase 273: ordschur and ordeig -- reordering a Schur form.

ordschur(U, T, select) moves the selected eigenvalues of a Schur
decomposition to the top-left block (LAPACK dtrsen/ztrsen), so the
leading columns of Us span the corresponding invariant subspace.
select is a logical vector over the eigenvalues (in ordeig order) or
one of 'lhp', 'rhp', 'udi', 'udo'.  ordeig(T) reads the eigenvalues
off a (quasi-)triangular Schur factor, 2x2 blocks included.
"""


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]

    def _square(v, fname, what):
        a = H["as_array"](v)
        if not isinstance(a, np.ndarray) or a.ndim != 2 \
                or a.shape[0] != a.shape[1] or a.size == 0:
            raise EvalError(f"{fname}: {what} ماتریس مربعی ناتهی است")
        a = np.asarray(a, dtype=complex) if np.iscomplexobj(a) \
            else np.asarray(a, dtype=float)
        if not np.all(np.isfinite(a)):
            raise EvalError(f"{fname}: {what} نباید NaN یا Inf داشته باشد")
        return a

    def _eigs_of(T, fname):
        """Eigenvalues of a quasi-upper-triangular T, in order."""
        n = T.shape[0]
        tol = 1e-10 * max(1.0, np.linalg.norm(T))
        # Below the first subdiagonal everything must vanish.
        for i in range(2, n):
            if np.any(np.abs(T[i, :i - 1]) > tol):
                raise EvalError(
                    f"{fname}: T شبه‌بالامثلثی نیست؛ خروجی schur لازم است")
        e = np.zeros(n, dtype=complex)
        i = 0
        while i < n:
            if i + 1 < n and abs(T[i + 1, i]) > tol:
                if np.iscomplexobj(T):
                    raise EvalError(
                        f"{fname}: در شور مختلط زیرقطر باید صفر باشد")
                blk = T[i:i + 2, i:i + 2]
                tr, det = np.trace(blk), np.linalg.det(blk)
                disc = np.sqrt(complex(tr * tr / 4 - det))
                e[i] = tr / 2 + disc
                e[i + 1] = tr / 2 - disc
                i += 2
            else:
                e[i] = T[i, i]
                i += 1
        return e

    def ordeig(it, a):
        if len(a) != 1:
            raise EvalError("ordeig یک ورودی می‌خواهد: e = ordeig(T)")
        T = _square(a[0], "ordeig", "T")
        e = _eigs_of(T, "ordeig").reshape(-1, 1)
        if np.all(e.imag == 0):
            e = e.real
        return e

    def ordschur(it, a):
        if len(a) != 3:
            raise EvalError(
                "ordschur سه ورودی می‌خواهد: "
                "[Us, Ts] = ordschur(U, T, select)")
        U = _square(a[0], "ordschur", "U")
        T = _square(a[1], "ordschur", "T")
        if U.shape != T.shape:
            raise EvalError("ordschur: U و T باید هم‌اندازه باشند")
        n = T.shape[0]
        e = _eigs_of(T, "ordschur")
        kw = H["text_of"](a[2])
        if kw is not None:
            key = kw.strip().lower()
            if key == "lhp":
                select = e.real < 0
            elif key == "rhp":
                select = e.real > 0
            elif key == "udi":
                select = np.abs(e) < 1
            elif key == "udo":
                select = np.abs(e) > 1
            else:
                raise EvalError(
                    "ordschur: select بردار منطقی یا یکی از "
                    "'lhp' و 'rhp' و 'udi' و 'udo' است")
        else:
            s = H["as_array"](a[2])
            if not isinstance(s, np.ndarray) or s.size != n \
                    or np.iscomplexobj(s):
                raise EvalError(
                    f"ordschur: select باید بردار منطقی {n}تایی باشد")
            select = np.asarray(s, dtype=float).ravel() != 0
        # A conjugate pair (2x2 real block) moves together.
        if not np.iscomplexobj(T):
            tol = 1e-10 * max(1.0, np.linalg.norm(T))
            i = 0
            while i + 1 < n:
                if abs(T[i + 1, i]) > tol:
                    if select[i] != select[i + 1]:
                        raise EvalError(
                            "ordschur: جفت مزدوج (بلوک 2×2) باید با هم "
                            "انتخاب یا با هم رد شود")
                    i += 2
                else:
                    i += 1
        from scipy.linalg import lapack
        sel = select.astype(np.int32)
        if np.iscomplexobj(T) or np.iscomplexobj(U):
            Ts, Us, w, m, scond, sep, info = lapack.ztrsen(
                sel, np.asarray(T, dtype=complex),
                np.asarray(U, dtype=complex), job="N", wantq=1)
        else:
            Ts, Us, wr, wi, m, scond, sep, info = lapack.dtrsen(
                sel, T, U, job="N", wantq=1)
        if info != 0:
            raise EvalError(
                "ordschur: مرتب‌سازی LAPACK ناتمام ماند؛ مقادیر "
                "ویژهٔ انتخابی بیش از حد به بقیه نزدیک‌اند")
        return H["multi_out"](it, [Us, Ts])

    cat = "جبر خطی"
    return {
        "ordschur": (ordschur,
                     "[Us, Ts] = ordschur(U, T, select)\n"
                     "تجزیهٔ شور را چنان بازمرتب می‌کند که مقادیر ویژهٔ "
                     "انتخابی در بلوک بالا-چپ Ts بنشینند و ستون‌های "
                     "نخست Us زیرفضای ناوردای متناظر را بسازند؛ select "
                     "بردار منطقی به ترتیب ordeig یا 'lhp'/'rhp'/'udi'/"
                     "'udo' است و جفت مزدوج با هم حرکت می‌کند.\n"
                     "مثال: [U, T] = schur(diag([3 1 2])); "
                     "[Us, Ts] = ordschur(U, T, 'udi');",
                     (3, 2), cat),
        "ordeig": (ordeig,
                   "e = ordeig(T)\n"
                   "مقادیر ویژه را از عامل شور شبه‌بالامثلثی T می‌خواند، "
                   "با بلوک‌های 2×2 برای جفت‌های مزدوج؛ ترتیب همان "
                   "ترتیب قطر است و مبنای بردار select در ordschur است.\n"
                   "مثال: e = ordeig([0 -1 0; 1 0 0; 0 0 5]);",
                   (1, 1), cat),
    }
