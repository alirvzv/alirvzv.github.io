"""Phase 791: heteroskedastic Tobit (stronger variant of phase 188).

[b, stats] = tobithet(X, y, Z[, lower])
    Latent y* = b0 + X b + sigma_i eps with log sigma_i = g0 + Z g;
    y is censored below at lower (default 0).  The plain `tobit`
    (phase 188) forces one sigma for all observations, which biases
    the slopes when the spread varies; here the variance equation is
    estimated jointly by maximum likelihood (BFGS, analytic
    gradient).  Z = [] collapses to the homoskedastic model.
    stats: gamma (variance equation), se/segamma, t, p, loglik,
    fitted sigma_i, nleft.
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
        if not isinstance(a, np.ndarray) or a.ndim != 2:
            raise EvalError(f"{name}: ورودی باید ماتریس عددی باشد")
        if np.iscomplexobj(a):
            raise EvalError(f"{name}: داده باید حقیقی باشد")
        a = a.astype(float)
        if a.size and not np.all(np.isfinite(a)):
            raise EvalError(f"{name}: دادهٔ گمشده یا نامتناهی پذیرفته نیست")
        return a

    def tobithet(it, a):
        if not 3 <= len(a) <= 4:
            raise EvalError("tobithet سه یا چهار ورودی می‌خواهد: "
                            "[b, stats] = tobithet(X, y, Z, lower)")
        X = mat("tobithet", a[0])
        y = mat("tobithet", a[1])
        Z = mat("tobithet", a[2])
        if min(y.shape) != 1 or y.size == 0:
            raise EvalError("tobithet: y بردار پاسخ است")
        y = y.ravel()
        n = len(y)
        if X.shape[0] != n:
            raise EvalError("tobithet: شمار سطرهای X و y برابر نیست")
        if Z.size == 0:
            Z = np.empty((n, 0))
        elif Z.shape[0] != n:
            raise EvalError("tobithet: شمار سطرهای Z و y برابر نیست")
        lower = 0.0
        if len(a) >= 4 and np.asarray(a[3]).size:
            lower = float(H["scalar"](a[3]))
        if np.isnan(lower):
            raise EvalError("tobithet: lower عدد است یا -inf")
        tol = 1e-9 * (1 + np.max(np.abs(y)))
        if np.isfinite(lower) and np.any(y < lower - tol):
            raise EvalError("tobithet: y زیر مرز سانسور است")
        left = y <= lower + tol if np.isfinite(lower) \
            else np.zeros(n, bool)
        unc = ~left
        D = np.column_stack([np.ones(n), X])
        W = np.column_stack([np.ones(n), Z])
        k, g = D.shape[1], W.shape[1]
        if np.sum(unc) <= k + g:
            raise EvalError("tobithet: مشاهدهٔ سانسورنشده کم است")
        if np.linalg.matrix_rank(D) < k or \
                np.linalg.matrix_rank(W) < g:
            raise EvalError("tobithet: ستون‌های X یا Z وابسته‌اند")
        from scipy import stats as _st
        from scipy.optimize import minimize

        def nll_grad(theta):
            b, gam = theta[:k], theta[k:]
            mu = D @ b
            logsig = W @ gam
            sigma = np.exp(np.clip(logsig, -30, 30))
            ll = 0.0
            grad_b = np.zeros(k)
            grad_g = np.zeros(g)
            if np.any(unc):
                z = (y[unc] - mu[unc]) / sigma[unc]
                ll += float(np.sum(_st.norm.logpdf(z)
                                   - logsig[unc]))
                grad_b += D[unc].T @ (z / sigma[unc])
                grad_g += W[unc].T @ (z ** 2 - 1)
            if np.any(left):
                av = (lower - mu[left]) / sigma[left]
                logcdf = _st.norm.logcdf(av)
                lam = np.exp(_st.norm.logpdf(av) - logcdf)
                ll += float(np.sum(logcdf))
                grad_b += D[left].T @ (-lam / sigma[left])
                grad_g += W[left].T @ (-lam * av)
            return -ll, -np.concatenate([grad_b, grad_g])

        b0, *_ = np.linalg.lstsq(D[unc], y[unc], rcond=None)
        s0 = max(float(np.std(y[unc] - D[unc] @ b0)), 1e-6)
        theta0 = np.concatenate([b0, [np.log(s0)], np.zeros(g - 1)])
        sol = minimize(nll_grad, theta0, jac=True, method="BFGS",
                       options={"gtol": 1e-10, "maxiter": 1000})
        if not np.all(np.isfinite(sol.x)):
            raise EvalError("tobithet: بیشینه‌سازی همگرا نشد")
        theta = sol.x
        b, gam = theta[:k], theta[k:]
        m = k + g
        hess = np.empty((m, m))
        for j in range(m):
            h = 1e-6 * max(1.0, abs(theta[j]))
            tp = theta.copy(); tp[j] += h
            tm = theta.copy(); tm[j] -= h
            hess[:, j] = (nll_grad(tp)[1] - nll_grad(tm)[1]) / (2 * h)
        hess = (hess + hess.T) / 2
        try:
            cov_all = np.linalg.inv(hess)
        except np.linalg.LinAlgError:
            raise EvalError("tobithet: ماتریس اطلاعات تکین است") from None
        se_all = np.sqrt(np.maximum(np.diag(cov_all), 0))
        se, segamma = se_all[:k], se_all[k:]
        with np.errstate(divide="ignore", invalid="ignore"):
            tstat = np.where(se > 0, b / np.where(se > 0, se, 1), np.inf)
        pval = 2 * _st.norm.sf(np.abs(tstat))
        sigma_i = np.exp(W @ gam)
        stats = StructArray(
            ["gamma", "se", "segamma", "t", "p", "loglik", "sigma",
             "nleft", "nobs"],
            [[{"gamma": gam.reshape(-1, 1), "se": se.reshape(-1, 1),
               "segamma": segamma.reshape(-1, 1),
               "t": tstat.reshape(-1, 1), "p": pval.reshape(-1, 1),
               "loglik": np.array([[-float(sol.fun)]]),
               "sigma": sigma_i.reshape(-1, 1),
               "nleft": np.array([[float(np.sum(left))]]),
               "nobs": np.array([[float(n)]])}]])
        return multi_out(it, [b.reshape(-1, 1), stats])

    return {
        "tobithet": (tobithet,
                     "[b, stats] = tobithet(X, y, Z, lower)\n"
                     "توبیت ناهم‌واریانسی، گونهٔ قوی‌تر tobit فاز ۱۸۸: "
                     "متغیر پنهان y* = b0 + Xb + sigma_i*eps است با "
                     "log sigma_i = g0 + Zg و y از پایین در lower "
                     "(پیش‌فرض صفر) سانسور می‌شود؛ معادلهٔ واریانس "
                     "هم‌زمان با معادلهٔ میانگین با بیشینهٔ درست‌نمایی "
                     "برآورد می‌شود، چون sigma ثابت زیر ناهم‌واریانسی "
                     "شیب‌ها را منحرف می‌کند. Z تهی مدل هم‌واریانسی "
                     "است. stats ضرایب واریانس (gamma)، خطاهای معیار، "
                     "loglik و sigma برازش‌شدهٔ هر مشاهده را دارد.\n"
                     "مثال: [b, stats] = tobithet(sin((1:80)'), "
                     "max(0, 0.5 + sin((1:80)') + 0.2*cos((1:80)')), "
                     "cos((1:80)'))",
                     (4, 2), "مالی و اقتصادسنجی"),
    }
