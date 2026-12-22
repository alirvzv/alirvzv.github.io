"""Phase 212: lscov - least squares with known covariance (GLS)."""


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]
    as_array = H["as_array"]
    text_of = H["text_of"]
    multi_out = H["multi_out"]

    def err(msg):
        raise EvalError(msg)

    def real(name, v, what):
        if text_of(v) is not None:
            err(f"{name}: {what} عددی است، نه رشته")
        a = as_array(v)
        if not isinstance(a, np.ndarray) or a.ndim != 2:
            err(f"{name}: {what} ماتریس عددی دوبعدی است")
        if np.iscomplexobj(a):
            if np.any(a.imag != 0):
                err(f"{name}: {what} باید حقیقی باشد")
            a = a.real
        a = a.astype(float)
        if not np.all(np.isfinite(a)):
            err(f"{name}: {what} باید متناهی باشد (NaN و Inf نه)")
        return a

    def lscov(it, a):
        if len(a) not in (2, 3, 4):
            err("lscov دو تا چهار ورودی می‌خواهد: "
                "[x, stdx, mse, S] = lscov(A, b, V) یا "
                "lscov(A, b, V, 'orth')")
        A = real("lscov", a[0], "A")
        b = real("lscov", a[1], "b")
        n, p = A.shape
        if n == 0 or p == 0:
            err("lscov: A ناتهی است")
        if b.shape != (n, 1):
            err(f"lscov: b بردار ستونی {n} در 1 است تا با سطرهای "
                "A بخواند")
        alg = "chol"
        rest = list(a[2:])
        if rest and text_of(rest[-1]) is not None:
            alg = text_of(rest.pop()).strip().lower()
            if alg not in ("chol", "orth"):
                err("lscov: الگوریتم 'chol' یا 'orth' است")
        if len(rest) > 1:
            err("lscov: فقط یک ماتریس کوواریانس V داده می‌شود")
        if rest:
            V = real("lscov", rest[0], "V")
        else:
            V = np.eye(n)
        # Whitening matrix W with W'W = V^{-1}: solve min ||W(Ax-b)||.
        if V.shape == (n, 1) or V.shape == (1, n):
            var = V.ravel()
            if np.any(var <= 0):
                err("lscov: واریانس‌های قطر V باید مثبت باشند")
            W = np.diag(1.0 / np.sqrt(var))
            vinv_resid = lambda r: r / var  # noqa: E731
        elif V.shape == (n, n):
            if not np.allclose(V, V.T, rtol=1e-10, atol=1e-12):
                err("lscov: ماتریس کوواریانس V متقارن است")
            V = (V + V.T) / 2
            if alg == "chol":
                try:
                    L = np.linalg.cholesky(V)
                except np.linalg.LinAlgError:
                    err("lscov: V باید معین مثبت باشد (تجزیهٔ "
                        "چولسکی ندارد)؛ با 'orth' هم V نیمه‌معین "
                        "مثبتِ تمام‌رتبه لازم است")
                # V = L L', W = L^{-1}
                W = np.linalg.solve(L, np.eye(n))
            else:
                w, Q = np.linalg.eigh(V)
                tol = max(n, 1) * np.finfo(float).eps * \
                    max(float(w.max()), 1.0)
                if w.min() <= tol:
                    err("lscov: V باید معین مثبت باشد؛ مقدار ویژهٔ "
                        "نامثبت دارد")
                W = (Q / np.sqrt(w)) @ Q.T
            vinv_resid = lambda r: np.linalg.solve(V, r)  # noqa: E731
        else:
            err(f"lscov: V یا ماتریس کوواریانس {n} در {n} است یا "
                f"بردار واریانس‌های قطر با {n} درایه")
        Aw = W @ A
        bw = W @ b.ravel()
        # SVD solution: minimum-norm x when A is rank deficient.
        U, s, Vt = np.linalg.svd(Aw, full_matrices=False)
        tol = max(Aw.shape) * np.finfo(float).eps * \
            (s[0] if len(s) else 0.0)
        rank = int(np.sum(s > tol))
        sinv = np.where(s > tol, 1.0 / np.where(s > tol, s, 1), 0.0)
        x = Vt.T @ (sinv * (U.T @ bw))
        resid = b.ravel() - A @ x
        dof = n - rank
        quad = float(resid @ vinv_resid(resid))
        if dof > 0:
            mse = quad / dof
        else:
            # No degrees of freedom: mse is the weighted mean square
            # itself (0 for an exact fit), S cannot be scaled.
            mse = quad / n if n else 0.0
        # Covariance of x: mse * pinv(A' V^{-1} A) via the SVD.
        cov_unscaled = (Vt.T * (sinv ** 2)) @ Vt
        S = mse * cov_unscaled
        S = (S + S.T) / 2
        stdx = np.sqrt(np.maximum(np.diag(S), 0.0))
        return multi_out(it, [x.reshape(-1, 1),
                              stdx.reshape(-1, 1),
                              np.array([[mse]]), S])

    return {
        "lscov": (lscov,
                  "[x, stdx, mse, S] = lscov(A, b, V)  یا  "
                  "lscov(A, b, V, 'orth')\n"
                  "کمترین مربعات تعمیم‌یافته با کوواریانس معلوم "
                  "خطاها: x کمینه‌کنندهٔ (b-Ax)'*inv(V)*(b-Ax) است؛ "
                  "V ماتریس کوواریانس معین مثبت n در n یا بردار "
                  "واریانس‌های قطر است و بی V همانی گرفته می‌شود. "
                  "stdx خطای معیار هر ضریب، mse میانگین مربع "
                  "وزن‌دار مانده‌ها بر درجهٔ آزادی و S = mse*"
                  "inv(A'*inv(V)*A) کوواریانس برآورد است. 'chol' "
                  "(پیش‌فرض) با چولسکی V و 'orth' با تجزیهٔ طیفی "
                  "سفید می‌کند؛ A کم‌رتبه جواب کمینه‌نرم می‌گیرد.\n"
                  "مثال: [x, stdx, mse, S] = lscov([1 0; 1 1; 1 2], "
                  "[1; 2; 2], diag([1 1 4]))",
                  (-1, 4), "آمار و احتمال"),
    }
