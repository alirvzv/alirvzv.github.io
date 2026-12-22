"""Phase 188: Tobit censored regression.

[b, stats] = tobit(X, y[, lower, upper, const])
    Latent y* = b0 + X b + sigma*eps, eps ~ N(0,1); the observed y is
    y* clipped to [lower, upper] (defaults lower = 0, upper = Inf, the
    classic Tobit). Estimated by maximum likelihood (BFGS with the
    analytic gradient); standard errors from the observed information.
    const = 'off' drops the intercept. stats fields: sigma, se, t, p,
    covb, loglik, nleft, nright, nobs.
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

    def tobit(it, a):
        if not 2 <= len(a) <= 5:
            raise EvalError("tobit دو تا پنج ورودی می‌خواهد: [b, stats] = "
                            "tobit(X, y, lower, upper, const)")
        X = mat("tobit", a[0])
        y = mat("tobit", a[1])
        if min(y.shape) != 1:
            raise EvalError("tobit: y بردار پاسخ است")
        y = y.ravel()
        n = len(y)
        if X.shape[0] != n:
            raise EvalError("tobit: شمار سطرهای X و y برابر نیست")
        lower, upper = 0.0, np.inf
        if len(a) >= 3 and np.asarray(a[2]).size:
            lower = float(H["scalar"](a[2]))
        if len(a) >= 4 and np.asarray(a[3]).size:
            upper = float(H["scalar"](a[3]))
        if np.isnan(lower) or np.isnan(upper) or not lower < upper:
            raise EvalError("tobit: باید lower < upper باشد")
        const = True
        if len(a) >= 5:
            t = H["text_of"](a[4])
            if t is None or t.strip().lower() not in ("on", "off"):
                raise EvalError("tobit: const یا 'on' است یا 'off'")
            const = t.strip().lower() == "on"
        tol = 1e-9 * (1 + np.max(np.abs(y)))
        if np.any(y < lower - tol) or np.any(y > upper + tol):
            raise EvalError("tobit: y بیرون بازهٔ [lower, upper] است؛ "
                            "دادهٔ سانسورشده در مرز می‌نشیند")
        left = y <= lower + tol if np.isfinite(lower) else np.zeros(n, bool)
        right = y >= upper - tol if np.isfinite(upper) else np.zeros(n, bool)
        unc = ~(left | right)
        D = np.column_stack([np.ones(n), X]) if const else X
        k = D.shape[1]
        if np.sum(unc) <= k:
            raise EvalError("tobit: مشاهدهٔ سانسورنشده برای برآورد کم است "
                            f"({int(np.sum(unc))} در برابر {k} پارامتر)")
        if np.linalg.matrix_rank(D) < k:
            raise EvalError("tobit: ستون‌های X وابستهٔ خطی‌اند")
        from scipy import stats as _st
        from scipy.optimize import minimize

        def nll_grad(theta):
            b, log_sigma = theta[:k], theta[k]
            sigma = np.exp(log_sigma)
            mu = D @ b
            ll = 0.0
            grad_b = np.zeros(k)
            grad_ls = 0.0
            if np.any(unc):
                z = (y[unc] - mu[unc]) / sigma
                ll += float(np.sum(_st.norm.logpdf(z) - log_sigma))
                grad_b += D[unc].T @ (z / sigma)
                grad_ls += float(np.sum(z ** 2 - 1))
            for mask, bound, sign in ((left, lower, -1.0),
                                      (right, upper, 1.0)):
                if np.any(mask):
                    # a = sign*(mu-bound)/sigma for right, (bound-mu)/sigma
                    # for left; ll = log Phi(a)
                    av = sign * (mu[mask] - bound) / sigma \
                        if sign > 0 else (bound - mu[mask]) / sigma
                    logcdf = _st.norm.logcdf(av)
                    lam = np.exp(_st.norm.logpdf(av) - logcdf)
                    ll += float(np.sum(logcdf))
                    grad_b += sign * (D[mask].T @ (lam / sigma))
                    grad_ls += float(np.sum(-lam * av))
            grad = np.concatenate([grad_b, [grad_ls]])
            return -ll, -grad

        # start from OLS on the uncensored observations
        b0, *_ = np.linalg.lstsq(D[unc], y[unc], rcond=None)
        resid0 = y[unc] - D[unc] @ b0
        s0 = max(float(np.std(resid0)), 1e-6)
        sol = minimize(nll_grad, np.concatenate([b0, [np.log(s0)]]),
                       jac=True, method="BFGS",
                       options={"gtol": 1e-10, "maxiter": 1000})
        if not np.all(np.isfinite(sol.x)):
            raise EvalError("tobit: بیشینه‌سازی همگرا نشد")
        theta = sol.x
        b = theta[:k]
        sigma = float(np.exp(theta[k]))
        # observed information by central differences of the gradient
        m = k + 1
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
            raise EvalError("tobit: ماتریس اطلاعات تکین است؛ پارامترها "
                            "شناسایی‌پذیر نیستند")
        covb = cov_all[:k, :k]
        se = np.sqrt(np.maximum(np.diag(covb), 0))
        with np.errstate(divide="ignore", invalid="ignore"):
            tstat = np.where(se > 0, b / np.where(se > 0, se, 1), np.inf)
        pval = 2 * _st.norm.sf(np.abs(tstat))
        stats = StructArray(
            ["sigma", "se", "t", "p", "covb", "loglik",
             "nleft", "nright", "nobs"],
            [[{"sigma": np.array([[sigma]]),
               "se": se.reshape(-1, 1),
               "t": tstat.reshape(-1, 1),
               "p": pval.reshape(-1, 1),
               "covb": covb,
               "loglik": np.array([[-float(sol.fun)]]),
               "nleft": np.array([[float(np.sum(left))]]),
               "nright": np.array([[float(np.sum(right))]]),
               "nobs": np.array([[float(n)]])}]])
        return multi_out(it, [b.reshape(-1, 1), stats])

    return {
        "tobit": (tobit,
                  "[b, stats] = tobit(X, y, lower, upper, const)\n"
                  "رگرسیون توبیت برای پاسخ سانسورشده: متغیر پنهان "
                  "y* = b0 + Xb + sigma*eps و y مشاهده‌شده در بازهٔ "
                  "[lower, upper] بریده می‌شود (پیش‌فرض lower=0 و "
                  "upper=Inf). برآورد بیشینهٔ درست‌نمایی است و stats "
                  "sigma و خطای معیار و p و شمار سانسورها را دارد.\n"
                  "مثال: [b, stats] = tobit((1:20)', max(0, -2 + 0.3*(1:20)' + 0.1*sin((1:20)')))",
                  (5, 2), "آمار و احتمال"),
    }
