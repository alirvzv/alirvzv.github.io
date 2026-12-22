"""Phase 738: graphsignal (graph Fourier transform).

For an undirected weighted graph with adjacency A, the combinatorial
Laplacian L = D - A is eigendecomposed (eigenvalues ascending, the
graph frequencies).  The graph Fourier transform of a vertex signal
x is xhat = U' x; xlow keeps only components with eigenvalue at or
below cutoff (default: the median eigenvalue).  info reports the
Dirichlet smoothness x' L x, total variation, and the DC energy
share.
"""


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]
    multi_out = H["multi_out"]
    StructArray = H["StructArray"]
    text_of = H["text_of"]

    def num(v):
        return np.array([[float(v)]])

    def graphsignal(it, a):
        if len(a) not in (2, 3):
            raise EvalError("graphsignal دو یا سه ورودی می‌خواهد: "
                            "[xhat, U, lambda, xlow, info] = graphsignal(x, A, cutoff)")
        for name, v in (("x", a[0]), ("A", a[1])):
            if text_of(v) is not None:
                raise EvalError(f"graphsignal: {name} عددی است، نه رشته")
        x = H["as_array"](a[0])
        A = H["as_array"](a[1])
        if not isinstance(x, np.ndarray) or x.ndim != 2 or min(x.shape) != 1:
            raise EvalError("graphsignal: x بردار سیگنال روی رأس‌هاست")
        if not isinstance(A, np.ndarray) or A.ndim != 2 \
                or A.shape[0] != A.shape[1] or A.shape[0] < 2:
            raise EvalError("graphsignal: A ماتریس مجاورت مربعی است")
        for name, arr in (("x", x), ("A", A)):
            if np.iscomplexobj(arr) and np.any(arr.imag != 0):
                raise EvalError(f"graphsignal: {name} باید حقیقی باشد")
        x = np.real(x).astype(float).ravel()
        A = np.real(A).astype(float)
        if not (np.all(np.isfinite(x)) and np.all(np.isfinite(A))):
            raise EvalError("graphsignal: ورودی‌ها باید متناهی باشند")
        if len(x) != A.shape[0]:
            raise EvalError("graphsignal: طول x باید با شمار رأس‌های A برابر باشد")
        if A.shape[0] > 2000:
            raise EvalError("graphsignal: گراف بیش از 2000 رأس پشتیبانی نمی‌شود")
        if np.any(A < 0):
            raise EvalError("graphsignal: وزن‌های A باید نامنفی باشند")
        if not np.allclose(A, A.T, atol=1e-10):
            raise EvalError("graphsignal: A باید متقارن باشد (گراف بی‌جهت)")
        np.fill_diagonal(A, 0.0)
        L = np.diag(A.sum(axis=1)) - A
        lam, U = np.linalg.eigh(L)
        lam = np.maximum(lam, 0.0)
        cutoff = float(np.median(lam))
        if len(a) == 3:
            cutoff = float(H["scalar"](a[2]))
            if cutoff < 0:
                raise EvalError("graphsignal: cutoff نامنفی است")
        xhat = U.T @ x
        keep = lam <= cutoff + 1e-12
        xlow = U[:, keep] @ xhat[keep]
        smoothness = float(x @ L @ x)
        iu = np.triu_indices(len(x), 1)
        tv = float(np.sum(A[iu] * np.abs(x[iu[0]] - x[iu[1]])))
        energy = float(np.sum(xhat ** 2))
        fields = ["smoothness", "totalVariation", "dcEnergyRatio",
                  "cutoff", "keptModes"]
        row = {
            "smoothness": num(smoothness),
            "totalVariation": num(tv),
            "dcEnergyRatio": num(xhat[0] ** 2 / energy if energy > 0 else 0.0),
            "cutoff": num(cutoff),
            "keptModes": num(int(np.sum(keep))),
        }
        return multi_out(it, [xhat.reshape(-1, 1), U, lam.reshape(-1, 1),
                              xlow.reshape(-1, 1),
                              StructArray(fields, [[row]])])

    return {"graphsignal": (
        graphsignal,
        "[xhat, U, lambda, xlow, info] = graphsignal(x, A, cutoff)\n"
        "سیگنال گرافی: تبدیل فوریهٔ گرافی سیگنال رأسی x روی گراف بی‌جهت "
        "با مجاورت A؛ لاپلاسین D-A تجزیهٔ ویژه می‌شود، lambda بسامدهای "
        "گرافی صعودی و xhat برابر U'*x است. xlow فقط مؤلفه‌های با lambda "
        "تا cutoff (پیش‌فرض میانه) را نگه می‌دارد. info همواری دیریکله "
        "x'*L*x و تغییرات کلی را دارد.\n"
        "مثال: A = [0 1 0; 1 0 1; 0 1 0]; "
        "[xhat, U, lambda, xlow, info] = graphsignal([1;1;1], A)",
        (-1, 5), "پردازش سیگنال و تصویر")}
