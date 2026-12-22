"""Phase 731: compressed_sensing (OMP / IHT sparse recovery).

Recovers a k-sparse x from underdetermined measurements y = A x.
'omp' is orthogonal matching pursuit with least-squares refit on the
support at every step (exact for sufficiently incoherent A);
'iht' is iterative hard thresholding with step 1/L, L the largest
eigenvalue of A'A, which scales to larger problems.
"""


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]
    multi_out = H["multi_out"]
    StructArray = H["StructArray"]
    text_of = H["text_of"]

    def num(v):
        return np.array([[float(v)]])

    def mat(name, v):
        if text_of(v) is not None:
            raise EvalError(f"compressed_sensing: {name} ماتریس عددی است، نه رشته")
        a = H["as_array"](v)
        if not isinstance(a, np.ndarray) or a.ndim != 2 or a.size == 0:
            raise EvalError(f"compressed_sensing: {name} ماتریس عددی ناتهی است")
        if np.iscomplexobj(a):
            if np.any(a.imag != 0):
                raise EvalError(f"compressed_sensing: {name} باید حقیقی باشد")
            a = a.real
        a = a.astype(float)
        if not np.all(np.isfinite(a)):
            raise EvalError(f"compressed_sensing: {name} باید متناهی باشد")
        return a

    def compressed_sensing(it, a):
        if len(a) not in (3, 4):
            raise EvalError("compressed_sensing سه یا چهار ورودی می‌خواهد: "
                            "[x, info] = compressed_sensing(y, A, k, 'omp')")
        y = mat("y", a[0]).ravel()
        A = mat("A", a[1])
        if A.shape[0] != len(y):
            raise EvalError("compressed_sensing: شمار سطرهای A باید با طول y برابر باشد")
        if max(A.shape) > 4000:
            raise EvalError("compressed_sensing: ابعاد A بیش از 4000 پشتیبانی نمی‌شود")
        kv = H["scalar"](a[2])
        if kv != int(kv) or kv < 1 or kv > min(A.shape):
            raise EvalError("compressed_sensing: k عدد صحیح میان 1 و کمینهٔ ابعاد A است")
        k = int(kv)
        method = "omp"
        if len(a) == 4:
            t = text_of(a[3])
            if t is None or t.strip().lower() not in ("omp", "iht"):
                raise EvalError("compressed_sensing: روش 'omp' یا 'iht' است")
            method = t.strip().lower()
        norms = np.linalg.norm(A, axis=0)
        if np.any(norms == 0):
            raise EvalError("compressed_sensing: ستون صفر در A مجاز نیست")
        yn = np.linalg.norm(y)
        x = np.zeros(A.shape[1])
        if method == "omp":
            support = []
            resid = y.copy()
            for _ in range(k):
                corr = np.abs(A.T @ resid) / norms
                corr[support] = -1.0
                support.append(int(np.argmax(corr)))
                coef, *_ = np.linalg.lstsq(A[:, support], y, rcond=None)
                resid = y - A[:, support] @ coef
                if np.linalg.norm(resid) <= 1e-12 * max(yn, 1.0):
                    break
            x[support] = coef
            iters = len(support)
        else:
            L = float(np.linalg.eigvalsh(A.T @ A)[-1])
            if L <= 0:
                raise EvalError("compressed_sensing: A رتبهٔ صفر دارد")
            iters = 0
            for iters in range(1, 2001):
                grad = x + (A.T @ (y - A @ x)) / L
                keep = np.argsort(-np.abs(grad))[:k]
                new = np.zeros_like(x)
                new[keep] = grad[keep]
                if np.linalg.norm(new - x) <= 1e-12 * max(1.0, np.linalg.norm(x)):
                    x = new
                    break
                x = new
            support = sorted(int(i) for i in np.nonzero(x)[0])
            # Final least-squares refit on the found support (debiasing).
            if support:
                coef, *_ = np.linalg.lstsq(A[:, support], y, rcond=None)
                x = np.zeros_like(x)
                x[support] = coef
            resid = y - A @ x
        fields = ["support", "residualNorm", "relResidual", "iterations", "method"]
        row = {
            "support": np.array([sorted(s + 1 for s in support)], dtype=float)
                       if support else np.zeros((1, 0)),
            "residualNorm": num(np.linalg.norm(resid)),
            "relResidual": num(np.linalg.norm(resid) / yn if yn > 0 else 0.0),
            "iterations": num(iters),
            "method": method,
        }
        return multi_out(it, [x.reshape(-1, 1), StructArray(fields, [[row]])])

    return {"compressed_sensing": (
        compressed_sensing,
        "[x, info] = compressed_sensing(y, A, k, method)\n"
        "حسگری فشرده: بازیابی بردار k-تنک x از اندازه‌گیری‌های کم‌شمار "
        "y = A*x. روش 'omp' (پیش‌فرض) تعقیب تطابق متعامد با برازش کمترین "
        "مربعات روی تکیه‌گاه در هر گام است و 'iht' آستانه‌گذاری سخت تکراری "
        "با گام 1/L و برازش پایانی روی تکیه‌گاه. info تکیه‌گاه یک‌مبنا، "
        "نرم باقیمانده و شمار تکرار را دارد.\n"
        "مثال: A = [1 0 0.2 0; 0 1 0 0.2; 0.2 0 1 0; 0 0.2 0 1]; "
        "[x, info] = compressed_sensing(A*[0;3;0;-2], A, 2)",
        (-1, 2), "پردازش سیگنال و تصویر")}
