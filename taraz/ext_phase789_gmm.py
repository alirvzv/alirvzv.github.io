"""Phase 789: linear GMM (two-step efficient, heteroskedastic-robust).

[b, stats] = gmm(y, X, Z)
    Moment conditions E[Z'(y - b0 - X b)] = 0 with a constant added
    to both X and Z.  Step 1 is 2SLS; step 2 weights by the inverse
    of S = mean(e_i^2 z_i z_i'), the efficient weighting under
    heteroskedasticity.  stats: robust se/t/p and Hansen's J test of
    the overidentifying restrictions (NaN when just identified, in
    which case GMM equals IV exactly).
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
            raise EvalError(f"{name}: ورودی باید ماتریس عددی باشد") from None
        if not isinstance(a, np.ndarray) or a.ndim != 2 or a.size == 0:
            raise EvalError(f"{name}: ورودی باید ماتریس عددی ناتهی باشد")
        if np.iscomplexobj(a):
            raise EvalError(f"{name}: داده باید حقیقی باشد")
        a = a.astype(float)
        if not np.all(np.isfinite(a)):
            raise EvalError(f"{name}: دادهٔ گمشده یا نامتناهی پذیرفته نیست")
        return a

    def gmm(it, a):
        if len(a) != 3:
            raise EvalError("gmm سه ورودی می‌خواهد: "
                            "[b, stats] = gmm(y, X, Z)")
        y = mat("gmm", a[0])
        X = mat("gmm", a[1])
        Z = mat("gmm", a[2])
        if min(y.shape) != 1:
            raise EvalError("gmm: y بردار پاسخ است")
        y = y.ravel()
        n = len(y)
        if X.shape[0] != n or Z.shape[0] != n:
            raise EvalError("gmm: شمار سطرهای y و X و Z برابر نیست")
        k, m = X.shape[1], Z.shape[1]
        if m < k:
            raise EvalError(f"gmm: گشتاورها ({m}) از رگرسورها ({k}) "
                            "کمترند؛ مدل شناسایی نمی‌شود")
        if n <= m + 1:
            raise EvalError("gmm: مشاهده کم است")
        D = np.column_stack([np.ones(n), X])
        W = np.column_stack([np.ones(n), Z])
        if np.linalg.matrix_rank(W) < m + 1:
            raise EvalError("gmm: ابزارها وابستهٔ خطی‌اند")
        if np.linalg.matrix_rank(D) < k + 1:
            raise EvalError("gmm: رگرسورها وابستهٔ خطی‌اند")
        G = W.T @ D / n
        if np.linalg.matrix_rank(G) < k + 1:
            raise EvalError("gmm: گشتاورها پارامترها را شناسایی "
                            "نمی‌کنند (رتبهٔ ناقص)")

        def estimate(Wm):
            A = G.T @ Wm @ G
            return np.linalg.solve(A, G.T @ Wm @ (W.T @ y / n))

        # step 1: 2SLS weighting
        W1 = np.linalg.inv(W.T @ W / n)
        b1 = estimate(W1)
        e1 = y - D @ b1
        S = (W * e1[:, None]).T @ (W * e1[:, None]) / n
        try:
            W2 = np.linalg.inv(S)
        except np.linalg.LinAlgError:
            raise EvalError("gmm: ماتریس کوواریانس گشتاورها تکین است") \
                from None
        b = estimate(W2)
        e = y - D @ b
        covb = np.linalg.inv(G.T @ W2 @ G) / n
        se = np.sqrt(np.maximum(np.diag(covb), 0))
        from scipy import stats as _st
        with np.errstate(divide="ignore", invalid="ignore"):
            tstat = np.where(se > 0, b / np.where(se > 0, se, 1), np.inf)
        pval = 2 * _st.norm.sf(np.abs(tstat))
        if m > k:
            gbar = W.T @ e / n
            J = float(n * gbar @ W2 @ gbar)
            Jp = float(_st.chi2.sf(max(J, 0.0), m - k))
        else:
            J, Jp = float("nan"), float("nan")
        stats = StructArray(
            ["se", "t", "p", "covb", "J", "Jp", "Jdf", "resid", "nobs"],
            [[{"se": se.reshape(-1, 1), "t": tstat.reshape(-1, 1),
               "p": pval.reshape(-1, 1), "covb": covb,
               "J": np.array([[J]]), "Jp": np.array([[Jp]]),
               "Jdf": np.array([[float(m - k)]]),
               "resid": e.reshape(-1, 1),
               "nobs": np.array([[float(n)]])}]])
        return multi_out(it, [b.reshape(-1, 1), stats])

    return {
        "gmm": (gmm,
                "[b, stats] = gmm(y, X, Z)\n"
                "روش گشتاورهای تعمیم‌یافتهٔ خطی دومرحله‌ای با شرط‌های "
                "گشتاوری E[Z'(y-b0-Xb)]=0؛ ثابت به هر دو افزوده "
                "می‌شود. مرحلهٔ نخست 2SLS است و مرحلهٔ دوم با معکوس "
                "کوواریانس گشتاورها وزن می‌دهد، پس زیر ناهم‌واریانسی "
                "کاراست. stats خطای معیار مقاوم و آزمون J هانسن "
                "برای قیدهای بیش‌شناسایی را دارد؛ در شناسایی دقیق "
                "GMM همان IV است و J تعریف نمی‌شود.\n"
                "مثال: [b, stats] = gmm(sin((1:80)') + cos((1:80)'), "
                "sin((1:80)'), [cos((1:80)') sin(2*(1:80)')])",
                (3, 2), "مالی و اقتصادسنجی"),
    }
