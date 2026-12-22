"""Phase 278: ichol -- incomplete Cholesky factorization.

L = ichol(A) is IC(0): same sparsity pattern as tril(A), L L' approx
A, exact for tridiagonal A.  L = ichol(A, opts) with a struct:
  opts.type     'nofill' (default) or 'ict'
  opts.droptol  drop tolerance for ICT (relative to row norm)
  opts.diagcomp diagonal compensation added before factoring:
                A + diagcomp * diag(diag(A))  (scalar >= 0)
  opts.michol   'on' for the modified IC (dropped fill is added to
                the diagonal, preserving row sums)
A must be symmetric; a nonpositive pivot is a Persian error naming
diagcomp as the remedy, as MATLAB suggests.
"""
import math


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]
    StructArray = H["StructArray"]

    def _opts(v):
        if v is None:
            return {}
        if not isinstance(v, StructArray) or v.size != 1:
            raise EvalError(
                "ichol: opts ساختار است: "
                "struct('type', 'ict', 'droptol', 1e-3)")
        return v.data[0][0]

    def ichol(it, a):
        if len(a) not in (1, 2):
            raise EvalError(
                "ichol یک یا دو ورودی می‌خواهد: L = ichol(A, opts)")
        arr = H["as_array"](a[0])
        if not isinstance(arr, np.ndarray) or arr.ndim != 2 \
                or arr.shape[0] != arr.shape[1] or arr.size == 0:
            raise EvalError("ichol: A ماتریس مربعی ناتهی است")
        if np.iscomplexobj(arr):
            raise EvalError("ichol: این پیاده‌سازی حقیقی است")
        A = np.asarray(arr, dtype=float)
        if not np.all(np.isfinite(A)):
            raise EvalError("ichol: A نباید NaN یا Inf داشته باشد")
        n = A.shape[0]
        if not np.allclose(A, A.T, rtol=1e-10,
                           atol=1e-12 * max(1.0, np.linalg.norm(A))):
            raise EvalError("ichol: A باید متقارن باشد")
        opts = _opts(a[1] if len(a) == 2 else None)
        known = {"type", "droptol", "diagcomp", "michol"}
        unknown = set(opts) - known
        if unknown:
            raise EvalError(
                "ichol: گزینهٔ ناشناخته: " + "، ".join(sorted(unknown))
                + "؛ گزینه‌ها type و droptol و diagcomp و michol اند")
        typ = H["text_of"](opts.get("type", "nofill"))
        if typ is None or typ.strip().lower() not in ("nofill", "ict"):
            raise EvalError(
                "ichol: opts.type یکی از 'nofill' و 'ict' است")
        typ = typ.strip().lower()
        droptol = 0.0
        if "droptol" in opts:
            droptol = float(H["scalar"](opts["droptol"]))
            if droptol < 0 or not math.isfinite(droptol):
                raise EvalError("ichol: droptol نامنفی و متناهی است")
        diagcomp = 0.0
        if "diagcomp" in opts:
            diagcomp = float(H["scalar"](opts["diagcomp"]))
            if diagcomp < 0 or not math.isfinite(diagcomp):
                raise EvalError("ichol: diagcomp نامنفی و متناهی است")
        michol = H["text_of"](opts.get("michol", "off"))
        if michol is None or michol.strip().lower() not in ("on", "off"):
            raise EvalError("ichol: opts.michol یکی از 'on' و 'off' است")
        modified = michol.strip().lower() == "on"

        M = A.copy()
        if diagcomp > 0:
            M[np.diag_indices(n)] += diagcomp * np.diag(A)
        pattern = np.tril(M != 0)
        L = np.zeros((n, n))
        if typ == "nofill":
            # Column (IKJ) IC(0).  Modified IC compensates dropped
            # fill on BOTH diagonal entries, which is what makes
            # (L L') e = A e; that needs the column form, since the
            # j-th diagonal must be adjusted before row j is factored.
            work = np.tril(M).copy()
            for k in range(n):
                if work[k, k] <= 0:
                    raise EvalError(
                        f"ichol: محور نامثبت در ستون {k + 1}؛ A معین "
                        "مثبت نیست یا diagcomp لازم است "
                        "(struct('diagcomp', 0.1))")
                L[k, k] = math.sqrt(work[k, k])
                rows = [i for i in range(k + 1, n) if pattern[i, k]]
                for i in rows:
                    L[i, k] = work[i, k] / L[k, k]
                for i in rows:
                    for j in rows:
                        if j > i:
                            continue
                        upd = L[i, k] * L[j, k]
                        if pattern[i, j]:
                            work[i, j] -= upd
                        elif modified:
                            work[i, i] -= upd
                            work[j, j] -= upd
            return L
        if modified:
            raise EvalError(
                "ichol: michol با type='ict' در این پیاده‌سازی "
                "نمی‌شود؛ michol برای 'nofill' است")
        # Row-wise ICT: keep fill entries above the drop tolerance.
        work = np.tril(M).copy()
        for i in range(n):
            row_norm = np.linalg.norm(M[i])
            for k in range(i):
                if work[i, k] == 0:
                    continue
                if L[k, k] == 0:
                    raise EvalError(
                        "ichol: محور صفر؛ diagcomp را بزرگ‌تر کن")
                lik = work[i, k] / L[k, k]
                if abs(lik) >= droptol * max(row_norm, 1e-300) \
                        or pattern[i, k]:
                    L[i, k] = lik
                    work[i, i] -= lik * lik
                seg = slice(k + 1, i)  # diagonal handled above
                work[i, seg] -= lik * L[seg, k]
            if work[i, i] <= 0:
                raise EvalError(
                    f"ichol: محور نامثبت در سطر {i + 1}؛ A معین مثبت "
                    "نیست یا diagcomp لازم است "
                    "(struct('diagcomp', 0.1))")
            L[i, i] = math.sqrt(work[i, i])
        return L

    return {"ichol": (
        ichol,
        "L = ichol(A, opts)\n"
        "چولسکی ناقص: پیش‌فرض IC(0) با همان الگوی تنکی tril(A) و "
        "L*L' تقریب A (برای سه‌قطری دقیق)؛ opts ساختاری با type برابر "
        "'ict' و droptol برای نگه‌داشتن پرشدگی بزرگ، diagcomp برای "
        "جبران قطر و michol برابر 'on' برای IC اصلاح‌شدهٔ حافظ "
        "جمع سطرهاست. A باید متقارن باشد.\n"
        "مثال: L = ichol([4 1 0; 1 4 1; 0 1 4]);",
        (-1, 1), "جبر خطی")}
