"""Phase 788: instrumental variables by two-stage least squares.

[b, stats] = iv2sls(y, X, Z)
    Constant added to both X (regressors, endogenous included) and
    Z (instruments, excluded plus exogenous).  stats: se/t/p with
    the correct 2SLS variance, first-stage F for every regressor,
    Sargan overidentification statistic and its p (NaN when exactly
    identified), residuals.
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

    def iv2sls(it, a):
        if len(a) != 3:
            raise EvalError("iv2sls سه ورودی می‌خواهد: "
                            "[b, stats] = iv2sls(y, X, Z)")
        y = mat("iv2sls", a[0])
        X = mat("iv2sls", a[1])
        Z = mat("iv2sls", a[2])
        if min(y.shape) != 1:
            raise EvalError("iv2sls: y بردار پاسخ است")
        y = y.ravel()
        n = len(y)
        if X.shape[0] != n or Z.shape[0] != n:
            raise EvalError("iv2sls: شمار سطرهای y و X و Z برابر نیست")
        k, m = X.shape[1], Z.shape[1]
        if m < k:
            raise EvalError(f"iv2sls: ابزارها ({m}) از رگرسورها ({k}) "
                            "کمترند؛ مدل شناسایی نمی‌شود")
        if n <= m + 1:
            raise EvalError("iv2sls: مشاهده کم است")
        D = np.column_stack([np.ones(n), X])
        W = np.column_stack([np.ones(n), Z])
        if np.linalg.matrix_rank(W) < m + 1:
            raise EvalError("iv2sls: ابزارها وابستهٔ خطی‌اند")
        if np.linalg.matrix_rank(D) < k + 1:
            raise EvalError("iv2sls: رگرسورها وابستهٔ خطی‌اند")
        # projection of D on span(W)
        Q, _ = np.linalg.qr(W)
        Dhat = Q @ (Q.T @ D)
        A = Dhat.T @ D
        if np.linalg.matrix_rank(A) < k + 1:
            raise EvalError("iv2sls: ابزارها با رگرسورها همبستگی "
                            "کافی ندارند (رتبهٔ ناقص)")
        A_inv = np.linalg.inv(A)
        b = A_inv @ (Dhat.T @ y)
        resid = y - D @ b
        dof = n - k - 1
        sigma2 = float(resid @ resid) / dof
        covb = sigma2 * A_inv
        se = np.sqrt(np.maximum(np.diag(covb), 0))
        from scipy import stats as _st
        with np.errstate(divide="ignore", invalid="ignore"):
            tstat = np.where(se > 0, b / np.where(se > 0, se, 1), np.inf)
        pval = 2 * _st.t.sf(np.abs(tstat), dof)
        # first-stage F of the instruments for each regressor
        fsF = np.empty(k)
        for c in range(k):
            xc = X[:, c]
            fit = Q @ (Q.T @ xc)
            ssr_u = float(np.sum((xc - fit) ** 2))
            ssr_r = float(np.sum((xc - xc.mean()) ** 2))
            if ssr_u <= 0 or ssr_r <= ssr_u:
                fsF[c] = np.inf if ssr_r > 0 else 0.0
            else:
                fsF[c] = ((ssr_r - ssr_u) / m) / (ssr_u / (n - m - 1))
        # Sargan: n*R2 of residuals on all instruments
        if m > k:
            fit_r = Q @ (Q.T @ resid)
            tss = float(np.sum((resid - resid.mean()) ** 2))
            r2r = float(np.sum((fit_r - resid.mean()) ** 2)) / tss \
                if tss > 0 else 0.0
            sargan = n * r2r
            sarganp = float(_st.chi2.sf(sargan, m - k))
        else:
            sargan, sarganp = float("nan"), float("nan")
        stats = StructArray(
            ["se", "t", "p", "covb", "firststageF", "sargan",
             "sarganp", "resid", "nobs"],
            [[{"se": se.reshape(-1, 1), "t": tstat.reshape(-1, 1),
               "p": pval.reshape(-1, 1), "covb": covb,
               "firststageF": fsF.reshape(-1, 1),
               "sargan": np.array([[sargan]]),
               "sarganp": np.array([[sarganp]]),
               "resid": resid.reshape(-1, 1),
               "nobs": np.array([[float(n)]])}]])
        return multi_out(it, [b.reshape(-1, 1), stats])

    return {
        "iv2sls": (iv2sls,
                   "[b, stats] = iv2sls(y, X, Z)\n"
                   "متغیر ابزاری با کمترین مربعات دومرحله‌ای: ثابت به "
                   "هر دو افزوده می‌شود؛ X رگرسورها (درون‌زا و برون‌زا) "
                   "و Z ابزارهاست و شمار ابزارها نباید از رگرسورها "
                   "کمتر باشد. stats خطای معیار درست 2SLS، آمارهٔ F "
                   "مرحلهٔ نخست هر رگرسور (زیر ۱۰ یعنی ابزار ضعیف) و "
                   "آزمون سارگان بیش‌شناسایی را دارد.\n"
                   "مثال: [b, stats] = iv2sls(sin((1:80)') + "
                   "cos((1:80)'), sin((1:80)'), cos((1:80)'))",
                   (3, 2), "مالی و اقتصادسنجی"),
    }
