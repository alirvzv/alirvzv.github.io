"""Phase 792: Heckman sample-selection model (two-step).

[b, stats] = heckman(X, y, Z, s)
    Selection s = 1[Z gamma + u > 0] by probit; y = b0 + X b + e is
    observed only when s = 1 (values where s = 0 are ignored) and
    corr(u, e) = rho.  Step 2 regresses y on X and the inverse Mills
    ratio lambda = phi(Z gamma)/Phi(Z gamma); its coefficient is
    rho*sigma.  Constants are added to X and Z.  stats: gamma, imr
    coefficient, rho, sigma, (approximate) se/t/p, nsel.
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

    def heckman(it, a):
        if len(a) != 4:
            raise EvalError("heckman چهار ورودی می‌خواهد: "
                            "[b, stats] = heckman(X, y, Z, s)")
        X = mat("heckman", a[0])
        y = mat("heckman", a[1])
        Z = mat("heckman", a[2])
        s = mat("heckman", a[3])
        if min(y.shape) != 1 or min(s.shape) != 1:
            raise EvalError("heckman: y و s بردارند")
        y, s = y.ravel(), s.ravel()
        n = len(y)
        if X.shape[0] != n or Z.shape[0] != n or len(s) != n:
            raise EvalError("heckman: شمار سطرها برابر نیست")
        if not np.all((s == 0) | (s == 1)):
            raise EvalError("heckman: s شاخص گزینش و فقط صفر و یک است")
        nsel = int(np.sum(s == 1))
        if nsel == 0 or nsel == n:
            raise EvalError("heckman: هر دو حالت گزینش و عدم گزینش "
                            "لازم است")
        D = np.column_stack([np.ones(n), X])
        W = np.column_stack([np.ones(n), Z])
        if np.linalg.matrix_rank(W) < W.shape[1]:
            raise EvalError("heckman: ستون‌های Z وابسته‌اند")
        if nsel <= D.shape[1] + 1:
            raise EvalError("heckman: مشاهدهٔ گزینش‌شده کم است")
        from scipy import stats as _st

        # step 1: probit by Newton with step halving (bounded)
        def loglik(gam):
            p = np.clip(_st.norm.cdf(W @ gam), 1e-300, 1 - 1e-16)
            return float(np.sum(s * np.log(p)
                                + (1 - s) * np.log(1 - p)))

        gam = np.zeros(W.shape[1])
        ll = loglik(gam)
        converged = False
        for _ in range(100):
            eta = W @ gam
            p = _st.norm.cdf(eta)
            f = _st.norm.pdf(eta)
            denom = np.maximum(p * (1 - p), 1e-300)
            grad = W.T @ ((s - p) * f / denom)
            w = np.maximum(f ** 2 / denom, 1e-300)
            hess = (W * w[:, None]).T @ W
            try:
                step = np.linalg.solve(hess, grad)
            except np.linalg.LinAlgError:
                raise EvalError("heckman: معادلهٔ گزینش تکین است") \
                    from None
            scale = 1.0
            for _h in range(50):
                gam_new = gam + scale * step
                ll_new = loglik(gam_new)
                if ll_new >= ll - 1e-12:
                    break
                scale /= 2
            delta = np.max(np.abs(gam_new - gam))
            gam, ll = gam_new, ll_new
            if np.max(np.abs(gam)) > 50:
                raise EvalError("heckman: جدایی کامل در معادلهٔ گزینش")
            if delta < 1e-11:
                converged = True
                break
        if not converged:
            raise EvalError("heckman: پروبیت گزینش همگرا نشد")
        # step 2: outcome on selected with inverse Mills ratio
        eta = W @ gam
        sel = s == 1
        lam = _st.norm.pdf(eta[sel]) / np.maximum(
            _st.norm.cdf(eta[sel]), 1e-300)
        D2 = np.column_stack([D[sel], lam])
        if np.linalg.matrix_rank(D2) < D2.shape[1]:
            raise EvalError("heckman: نسبت میلز با X هم‌خط است؛ "
                            "متغیر گزینشِ بیرون از X لازم است")
        b_full, *_ = np.linalg.lstsq(D2, y[sel], rcond=None)
        resid = y[sel] - D2 @ b_full
        dof = nsel - D2.shape[1]
        sigma2_ols = float(resid @ resid) / dof
        covb = sigma2_ols * np.linalg.inv(D2.T @ D2)
        se_full = np.sqrt(np.maximum(np.diag(covb), 0))
        b = b_full[:-1]
        se = se_full[:-1]
        imr = float(b_full[-1])
        delta_i = lam * (lam + eta[sel])
        sigma2 = float(resid @ resid) / nsel \
            + imr ** 2 * float(np.mean(delta_i))
        sigma = float(np.sqrt(max(sigma2, 0.0)))
        rho = float(np.clip(imr / sigma, -0.999, 0.999)) \
            if sigma > 0 else 0.0
        with np.errstate(divide="ignore", invalid="ignore"):
            tstat = np.where(se > 0, b / np.where(se > 0, se, 1), np.inf)
        pval = 2 * _st.t.sf(np.abs(tstat), dof)
        stats = StructArray(
            ["gamma", "imr", "rho", "sigma", "se", "t", "p",
             "logliksel", "nsel", "nobs"],
            [[{"gamma": gam.reshape(-1, 1), "imr": np.array([[imr]]),
               "rho": np.array([[rho]]), "sigma": np.array([[sigma]]),
               "se": se.reshape(-1, 1), "t": tstat.reshape(-1, 1),
               "p": pval.reshape(-1, 1),
               "logliksel": np.array([[ll]]),
               "nsel": np.array([[float(nsel)]]),
               "nobs": np.array([[float(n)]])}]])
        return multi_out(it, [b.reshape(-1, 1), stats])

    return {
        "heckman": (heckman,
                    "[b, stats] = heckman(X, y, Z, s)\n"
                    "مدل گزینش نمونهٔ هکمن دومرحله‌ای: گزینش "
                    "s=1[Z*gamma+u>0] با پروبیت برآورد می‌شود و y "
                    "فقط وقتی s=1 دیده می‌شود (مقادیر s=0 نادیده "
                    "گرفته می‌شوند)؛ سپس y روی X و نسبت میلز معکوس "
                    "lambda=phi(Z*gamma)/Phi(Z*gamma) رگرس می‌شود که "
                    "ضریبش rho*sigma است. ثابت به X و Z افزوده "
                    "می‌شود. stats ضرایب گزینش، ضریب میلز، rho و "
                    "sigma و خطای معیار تقریبی را دارد؛ برای شناسایی "
                    "معتبر دست‌کم یک متغیر در Z بیرون از X باشد.\n"
                    "مثال: [b, stats] = heckman(sin((1:80)'), "
                    "1 + sin((1:80)') + 0.2*cos((1:80)'), "
                    "[sin((1:80)') cos((1:80)')], "
                    "double(cos((1:80)') + 0.5*sin((1:80)') > -0.5))",
                    (4, 2), "مالی و اقتصادسنجی"),
    }
