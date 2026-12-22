"""Phase 183: canonical correlation analysis (canoncorr).

[A, B, r, U, V, stats] = canoncorr(X, Y): canonical coefficients A, B,
canonical correlations r (descending), canonical scores U = (X-mean) A
and V = (Y-mean) B scaled to unit sample variance, and Bartlett's
sequential chi-square tests of r(k+1:end) = 0 in stats (wilks, chisq,
df, p column vectors). Method: QR of the centred data, then SVD of
Qx' Qy -- the numerically stable route, no covariance inversion.
"""


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]
    multi_out = H["multi_out"]
    StructArray = H["StructArray"]

    def mat(name, v):
        try:
            a = H["as_array"](v)
        except EvalError:
            raise EvalError(f"{name}: ورودی باید ماتریس عددی باشد")
        if not isinstance(a, np.ndarray) or a.ndim != 2 or a.size == 0:
            raise EvalError(f"{name}: ورودی باید ماتریس عددی ناتهی باشد")
        if np.iscomplexobj(a):
            raise EvalError(f"{name}: داده باید حقیقی باشد")
        a = a.astype(float)
        if not np.all(np.isfinite(a)):
            raise EvalError(f"{name}: دادهٔ گمشده یا نامتناهی پذیرفته نیست")
        return a

    def canoncorr(it, a):
        if len(a) != 2:
            raise EvalError("canoncorr دو ورودی می‌خواهد: "
                            "[A, B, r, U, V, stats] = canoncorr(X, Y)")
        X = mat("canoncorr", a[0])
        Y = mat("canoncorr", a[1])
        n, p = X.shape
        n2, q = Y.shape
        if n != n2:
            raise EvalError("canoncorr: X و Y باید شمار سطر یکسان داشته "
                            f"باشند ({n} در برابر {n2})")
        if n <= p + q + 1:
            raise EvalError("canoncorr: مشاهده‌ها برای آزمون بارتلت کم‌اند؛ "
                            f"n > p+q+1 لازم است (n={n}، p={p}، q={q})")
        Xc = X - X.mean(axis=0)
        Yc = Y - Y.mean(axis=0)
        if np.any(np.std(X, axis=0) == 0) or np.any(np.std(Y, axis=0) == 0):
            raise EvalError("canoncorr: ستون ثابت همبستگی متعارف ندارد")
        Qx, Rx = np.linalg.qr(Xc)
        Qy, Ry = np.linalg.qr(Yc)
        for nm, R in (("X", Rx), ("Y", Ry)):
            if np.min(np.abs(np.diag(R))) <= 1e-12 * np.max(np.abs(np.diag(R))):
                raise EvalError(f"canoncorr: ستون‌های {nm} وابستهٔ خطی‌اند؛ "
                                "ستون زائد را بردار")
        U_svd, r, Vt = np.linalg.svd(Qx.T @ Qy, full_matrices=False)
        r = np.clip(r, 0.0, 1.0)
        d = len(r)
        scale = np.sqrt(n - 1)
        A = np.linalg.solve(Rx, U_svd) * scale
        B = np.linalg.solve(Ry, Vt.T) * scale
        U = Xc @ A
        V = Yc @ B
        # deterministic sign: largest |loading| of each A column positive
        for j in range(d):
            k = int(np.argmax(np.abs(A[:, j])))
            if A[k, j] < 0:
                A[:, j] *= -1
                B[:, j] *= -1
                U[:, j] *= -1
                V[:, j] *= -1
        # Bartlett sequential tests
        from scipy import stats as _st
        wilks = np.empty(d)
        chisq = np.empty(d)
        df = np.empty(d)
        pval = np.empty(d)
        factor = n - 1 - (p + q + 1) / 2
        for k in range(d):
            lam = float(np.prod(1 - r[k:] ** 2))
            wilks[k] = lam
            df[k] = (p - k) * (q - k)
            if lam <= 0:
                chisq[k] = np.inf
                pval[k] = 0.0
            else:
                chisq[k] = -factor * np.log(lam)
                pval[k] = _st.chi2.sf(chisq[k], df[k])
        stats = StructArray(
            ["wilks", "chisq", "df", "p"],
            [[{"wilks": wilks.reshape(-1, 1),
               "chisq": chisq.reshape(-1, 1),
               "df": df.reshape(-1, 1),
               "p": pval.reshape(-1, 1)}]])
        return multi_out(it, [A, B, r.reshape(1, -1), U, V, stats])

    return {
        "canoncorr": (canoncorr,
                      "[A, B, r, U, V, stats] = canoncorr(X, Y)\n"
                      "تحلیل همبستگی متعارف دو دسته متغیر X و Y: ضرایب "
                      "متعارف A و B، همبستگی‌های متعارف r نزولی، نمره‌های "
                      "U و V با واریانس واحد، و آزمون‌های پیاپی بارتلت "
                      "(stats.wilks/chisq/df/p) برای صفر بودن rهای باقی‌مانده.\n"
                      "مثال: [A, B, r] = canoncorr([1 2; 2 1; 3 4; 4 3; 5 6; 6 5], [2 1; 1 3; 4 2; 3 5; 6 4; 5 7])",
                      (2, 6), "آمار و احتمال"),
    }
