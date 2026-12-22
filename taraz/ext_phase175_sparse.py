"""Phase 175: spsolve and ilu for sparse systems.

spsolve uses scipy's sparse LU (splu) on the CSC form, so a
SparseArray input stays sparse all the way. ilu is a genuine
ILU(0) factorisation -- same sparsity pattern as A, no fill --
implemented directly; [L, U] = ilu(A) with unit-diagonal L, so
L*U approximates A and equals it when A is tridiagonal.
"""


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]

    def dense(name, v):
        arr = H["as_array"](v)  # SparseArray densifies here
        if isinstance(arr, str) or arr.ndim != 2:
            raise EvalError(f"{name} ماتریس عددی دوبعدی می‌خواهد")
        return np.asarray(arr, dtype=float)

    def square(name, v):
        arr = dense(name, v)
        if arr.shape[0] != arr.shape[1] or arr.shape[0] == 0:
            raise EvalError(
                f"{name}: ماتریس باید مربعی و ناتهی باشد "
                f"(داده‌شده {arr.shape[0]}x{arr.shape[1]})")
        if not np.all(np.isfinite(arr)):
            raise EvalError(f"{name}: ماتریس NaN یا Inf دارد")
        return arr

    def spsolve(it, a):
        if len(a) != 2:
            raise EvalError(
                "spsolve دو ورودی می‌خواهد: x = spsolve(A, b)")
        A = square("spsolve", a[0])
        b = dense("spsolve", a[1])
        if b.shape[0] != A.shape[0]:
            raise EvalError(
                f"spsolve: b باید {A.shape[0]} سطر داشته باشد "
                f"(داده‌شده {b.shape[0]})")
        if not np.all(np.isfinite(b)):
            raise EvalError("spsolve: b مقدار NaN یا Inf دارد")
        from scipy import sparse
        from scipy.sparse.linalg import splu
        try:
            lu = splu(sparse.csc_matrix(A))
            x = lu.solve(b)
        except RuntimeError:
            raise EvalError(
                "spsolve: ماتریس تکین است و دستگاه جواب یکتا "
                "ندارد") from None
        x = np.asarray(x, dtype=float)
        if x.ndim == 1:
            x = x.reshape(-1, 1)
        if not np.all(np.isfinite(x)):
            raise EvalError(
                "spsolve: ماتریس تکین یا نزدیک به تکین است")
        return x

    def ilu(it, a):
        if len(a) != 1:
            raise EvalError("ilu یک ورودی می‌خواهد: [L, U] = ilu(A)")
        A = square("ilu", a[0])
        n = A.shape[0]
        # ILU(0): work on a copy, update only positions that are
        # nonzero in the original pattern.
        pattern = A != 0
        if not np.all(np.diag(pattern)):
            raise EvalError(
                "ilu: قطر اصلی صفر دارد؛ ILU(0) بدون محورگیری "
                "نمی‌شود (سطرها را جابه‌جا کن)")
        M = A.copy()
        for i in range(1, n):
            for k in range(i):
                if not pattern[i, k]:
                    continue
                if M[k, k] == 0:
                    raise EvalError(
                        "ilu: محور صفر در تجزیه؛ ماتریس برای "
                        "ILU(0) مناسب نیست")
                M[i, k] /= M[k, k]
                cols = pattern[i] & pattern[k]
                cols[:k + 1] = False
                M[i, cols] -= M[i, k] * M[k, cols]
        L = np.tril(M, -1) + np.eye(n)
        U = np.triu(M)
        return H["multi_out"](it, [L, U])

    cat = "جبر خطی"
    return {
        "spsolve": (spsolve,
                    "x = spsolve(A, b)\n"
                    "دستگاه تنک A*x = b را با تجزیهٔ LU تنک (scipy splu) حل می‌کند؛ A می‌تواند sparse یا چگال و b چند ستون داشته باشد. ماتریس تکین خطای فارسی روشن است.\n"
                    "مثال: x = spsolve(sparse([4 1; 1 3]), [1; 2])",
                    (2, 1), cat),
        "ilu": (ilu,
                "[L, U] = ilu(A)\n"
                "تجزیهٔ ناقص ILU(0): همان الگوی تنکی A و بدون پرشدگی، L با قطر یک و U مثلثی بالا؛ L*U تقریب A است و برای ماتریس سه‌قطری دقیق. پیش‌شرط‌ساز حل‌گرهای تکراری است.\n"
                "مثال: [L, U] = ilu([4 1 0; 1 4 1; 0 1 4])",
                (1, 2), cat),
    }
