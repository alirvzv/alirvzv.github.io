"""Phase 732: sparsecoding (batch OMP dictionary coding).

Codes every column of Y as a k-sparse combination of dictionary
atoms (columns of D) by orthogonal matching pursuit, with optional
early stop when the relative residual falls below tol.  Atoms are
normalised internally for selection; coefficients are reported in
the original atom scaling.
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
            raise EvalError(f"sparsecoding: {name} ماتریس عددی است، نه رشته")
        a = H["as_array"](v)
        if not isinstance(a, np.ndarray) or a.ndim != 2 or a.size == 0:
            raise EvalError(f"sparsecoding: {name} ماتریس عددی ناتهی است")
        if np.iscomplexobj(a):
            if np.any(a.imag != 0):
                raise EvalError(f"sparsecoding: {name} باید حقیقی باشد")
            a = a.real
        a = a.astype(float)
        if not np.all(np.isfinite(a)):
            raise EvalError(f"sparsecoding: {name} باید متناهی باشد")
        return a

    def sparsecoding(it, a):
        if len(a) not in (3, 4):
            raise EvalError("sparsecoding سه یا چهار ورودی می‌خواهد: "
                            "[X, info] = sparsecoding(Y, D, k, tol)")
        Y = mat("Y", a[0])
        D = mat("D", a[1])
        if D.shape[0] != Y.shape[0]:
            raise EvalError("sparsecoding: شمار سطرهای D و Y باید برابر باشد")
        if max(D.shape + Y.shape) > 4000:
            raise EvalError("sparsecoding: ابعاد بیش از 4000 پشتیبانی نمی‌شود")
        kv = H["scalar"](a[2])
        if kv != int(kv) or kv < 1 or kv > min(D.shape):
            raise EvalError("sparsecoding: k عدد صحیح میان 1 و کمینهٔ ابعاد D است")
        k = int(kv)
        tol = 0.0
        if len(a) == 4:
            tol = float(H["scalar"](a[3]))
            if not 0.0 <= tol < 1.0:
                raise EvalError("sparsecoding: tol میان 0 و 1 است")
        norms = np.linalg.norm(D, axis=0)
        if np.any(norms == 0):
            raise EvalError("sparsecoding: اتم صفر در D مجاز نیست")
        Dn = D / norms
        X = np.zeros((D.shape[1], Y.shape[1]))
        resid_norms = np.zeros(Y.shape[1])
        usage = np.zeros(D.shape[1])
        for j in range(Y.shape[1]):
            y = Y[:, j]
            yn = np.linalg.norm(y)
            support = []
            resid = y.copy()
            coef = np.zeros(0)
            for _ in range(k):
                corr = np.abs(Dn.T @ resid)
                corr[support] = -1.0
                support.append(int(np.argmax(corr)))
                coef, *_ = np.linalg.lstsq(D[:, support], y, rcond=None)
                resid = y - D[:, support] @ coef
                if np.linalg.norm(resid) <= max(tol, 1e-12) * max(yn, 1e-300):
                    break
            X[support, j] = coef
            resid_norms[j] = np.linalg.norm(resid)
            usage[support] += 1
        rel = float(np.linalg.norm(Y - D @ X) / max(np.linalg.norm(Y), 1e-300))
        fields = ["residualNorms", "relResidual", "atomUsage",
                  "unusedAtoms", "meanSparsity"]
        row = {
            "residualNorms": resid_norms.reshape(1, -1),
            "relResidual": num(rel),
            "atomUsage": usage.reshape(1, -1),
            "unusedAtoms": num(int(np.sum(usage == 0))),
            "meanSparsity": num(float(np.mean(np.sum(X != 0, axis=0)))),
        }
        return multi_out(it, [X, StructArray(fields, [[row]])])

    return {"sparsecoding": (
        sparsecoding,
        "[X, info] = sparsecoding(Y, D, k, tol)\n"
        "کدگذاری تنک دسته‌ای: هر ستون Y ترکیب k-تنکی از اتم‌های فرهنگ D "
        "(ستون‌های D) می‌شود، با تعقیب تطابق متعامد و برازش کمترین مربعات؛ "
        "tol اختیاری توقف زودهنگام بر پایهٔ باقیماندهٔ نسبی است. ضریب‌ها در "
        "مقیاس اصلی اتم‌ها گزارش می‌شوند و info نرم باقیماندهٔ هر سیگنال، "
        "کاربرد هر اتم و شمار اتم‌های بی‌کاربرد را دارد.\n"
        "مثال: D = [1 0 1; 0 1 1; 1 1 0]; "
        "[X, info] = sparsecoding([2;2;2], D, 2)",
        (-1, 2), "پردازش سیگنال و تصویر")}
