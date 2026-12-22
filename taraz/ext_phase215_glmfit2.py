"""Phase 215: glmfit2 - logistic (binomial GLM) regression.

Named glmfit2 because the core already provides glmfit; this variant
is the focused logistic form with convergence/separation reporting.
"""
import math


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]
    as_array = H["as_array"]
    text_of = H["text_of"]
    name_value = H["name_value"]
    multi_out = H["multi_out"]
    scalar = H["scalar"]
    StructArray = H["StructArray"]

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

    # Link functions: mu(eta), dmu/deta, eta(mu)
    def link_funcs(link):
        if link == "logit":
            return (lambda e: 1.0 / (1.0 + np.exp(-e)),
                    lambda e, m: m * (1.0 - m),
                    lambda m: np.log(m / (1.0 - m)))
        if link == "probit":
            from scipy.special import ndtr, ndtri
            return (lambda e: ndtr(e),
                    lambda e, m: np.exp(-0.5 * e ** 2)
                    / math.sqrt(2 * math.pi),
                    lambda m: ndtri(m))
        # cloglog
        return (lambda e: 1.0 - np.exp(-np.exp(e)),
                lambda e, m: np.exp(e - np.exp(e)),
                lambda m: np.log(-np.log(1.0 - m)))

    def glmfit2(it, a):
        if len(a) < 2:
            err("glmfit2 دو ورودی می‌خواهد: "
                "[b, dev, stats] = glmfit2(X, y) یا "
                "glmfit2(X, y, 'binomial')")
        X = real("glmfit2", a[0], "X")
        y_raw = real("glmfit2", a[1], "y")
        n, p = X.shape
        if n == 0:
            err("glmfit2: X ناتهی است")
        rest = list(a[2:])
        if rest and text_of(rest[0]) is not None and \
                text_of(rest[0]).strip().lower() in (
                    "binomial", "logistic"):
            rest.pop(0)
        opts = name_value("glmfit2", rest,
                          ["Constant", "Link", "Weights",
                           "MaxIter", "Tol"])
        constant = True
        if "Constant" in opts:
            t = text_of(opts["Constant"])
            if t is not None:
                if t.strip().lower() in ("on", "true"):
                    constant = True
                elif t.strip().lower() in ("off", "false"):
                    constant = False
                else:
                    err("glmfit2: Constant یکی از 'on' و 'off' است")
            else:
                try:
                    constant = bool(scalar(opts["Constant"]))
                except EvalError:
                    err("glmfit2: Constant یکی از 'on' و 'off' است")
        link = "logit"
        if "Link" in opts:
            t = text_of(opts["Link"])
            if t is None or t.strip().lower() not in (
                    "logit", "probit", "cloglog"):
                err("glmfit2: Link یکی از 'logit' و 'probit' و "
                    "'cloglog' است")
            link = t.strip().lower()
        max_iter = 100
        if "MaxIter" in opts:
            try:
                v = float(scalar(opts["MaxIter"]))
            except EvalError:
                err("glmfit2: MaxIter عدد صحیح مثبت است")
            if v != int(v) or v < 1:
                err("glmfit2: MaxIter عدد صحیح مثبت است")
            max_iter = int(v)
        tol = 1e-10
        if "Tol" in opts:
            try:
                tol = float(scalar(opts["Tol"]))
            except EvalError:
                err("glmfit2: Tol عدد مثبت است")
            if not tol > 0:
                err("glmfit2: Tol عدد مثبت است")
        # Response: 0/1 column, proportion column with Weights =
        # trials, or [successes trials] two-column form.
        trials = np.ones(n)
        if y_raw.shape == (n, 2):
            succ, trials = y_raw[:, 0], y_raw[:, 1]
            if np.any(trials <= 0) or np.any(succ < 0) \
                    or np.any(succ > trials):
                err("glmfit2: در فرم [موفقیت کوشش] باید "
                    "0 <= موفقیت <= کوشش و کوشش مثبت باشد")
            y = succ / trials
        elif y_raw.shape == (n, 1):
            y = y_raw.ravel()
            if "Weights" in opts:
                w = real("glmfit2", opts["Weights"], "Weights")
                if w.size != n or min(w.shape) != 1:
                    err("glmfit2: Weights برداری با یک وزن برای هر "
                        "مشاهده است")
                trials = w.ravel()
                if np.any(trials <= 0):
                    err("glmfit2: Weights (شمار کوشش) مثبت است")
                if np.any(y < 0) or np.any(y > 1):
                    err("glmfit2: با Weights پاسخ y نسبت موفقیت "
                        "در [0, 1] است")
            else:
                if np.any((y != 0) & (y != 1)):
                    err("glmfit2: پاسخ y یا 0/1 است یا نسبت با "
                        "'Weights' شمار کوشش یا [موفقیت کوشش] "
                        "دو ستونی")
        else:
            err(f"glmfit2: y یا ستون {n} در 1 است یا "
                f"[موفقیت کوشش] {n} در 2")
        if "Weights" in opts and y_raw.shape == (n, 2):
            err("glmfit2: با فرم دو ستونی y وزن جدا داده نمی‌شود")
        Xd = np.column_stack([np.ones(n), X]) if constant else X
        q = Xd.shape[1]
        if np.linalg.matrix_rank(Xd) < q:
            err("glmfit2: ستون‌های طرح (با عرض از مبدأ) وابستهٔ "
                "خطی‌اند؛ ستون تکراری یا ثابت را بردار")
        mu_of, dmu_of, eta_of = link_funcs(link)

        def loglik(beta):
            eta = Xd @ beta
            mu = np.clip(mu_of(eta), 1e-15, 1 - 1e-15)
            return float(np.sum(trials * (y * np.log(mu)
                                          + (1 - y)
                                          * np.log(1 - mu))))

        # Starting values from the overall proportion.
        p0 = np.clip(np.sum(trials * y) / np.sum(trials),
                     1e-6, 1 - 1e-6)
        beta = np.zeros(q)
        if constant:
            beta[0] = float(eta_of(np.array([p0]))[0])
        ll = loglik(beta)
        converged = False
        separated = False
        iterations = 0
        for iterations in range(1, max_iter + 1):
            eta = Xd @ beta
            mu = np.clip(mu_of(eta), 1e-15, 1 - 1e-15)
            dmu = dmu_of(eta, mu)
            var = mu * (1 - mu)
            # Fisher scoring (IRLS): W = trials * dmu^2 / var
            W = trials * dmu ** 2 / var
            grad = Xd.T @ (trials * (y - mu) * dmu / var)
            hess = (Xd.T * W) @ Xd
            try:
                step = np.linalg.solve(hess, grad)
            except np.linalg.LinAlgError:
                err("glmfit2: ماتریس اطلاعات تکین شد؛ داده‌ها "
                    "جدایی کامل دارند یا طرح بدحالت است")
            # Step halving keeps the log-likelihood monotone.
            shrink = 1.0
            while shrink > 1e-10:
                cand = beta + shrink * step
                ll_cand = loglik(cand)
                if ll_cand >= ll - 1e-12:
                    break
                shrink /= 2
            delta = shrink * step
            beta = beta + delta
            ll_new = loglik(beta)
            if np.max(np.abs(beta)) > 1e6:
                separated = True
                ll = ll_new
                break
            if np.max(np.abs(delta)) < tol and \
                    abs(ll_new - ll) < tol:
                ll = ll_new
                converged = True
                break
            ll = ll_new
        eta = Xd @ beta
        mu = np.clip(mu_of(eta), 1e-15, 1 - 1e-15)
        dmu = dmu_of(eta, mu)
        W = trials * dmu ** 2 / (mu * (1 - mu))
        hess = (Xd.T * W) @ Xd
        try:
            covb = np.linalg.inv(hess)
        except np.linalg.LinAlgError:
            covb = np.linalg.pinv(hess)
        covb = (covb + covb.T) / 2
        se = np.sqrt(np.maximum(np.diag(covb), 0.0))
        with np.errstate(divide="ignore", invalid="ignore"):
            z = np.where(se > 0, beta / np.where(se > 0, se, 1),
                         np.nan)
        pvals = np.array([math.erfc(abs(float(t)) / math.sqrt(2))
                          if np.isfinite(t) else np.nan
                          for t in z])
        # Deviance against the saturated model.
        def ll_sat():
            m = np.clip(y, 1e-15, 1 - 1e-15)
            return float(np.sum(trials * (y * np.log(m)
                                          + (1 - y)
                                          * np.log(1 - m))))
        dev = 2.0 * (ll_sat() - ll)
        dfe = int(n - q)
        pearson = (y - mu) * np.sqrt(trials / (mu * (1 - mu)))
        if np.max(np.abs(beta)) > 50:
            # Coefficients running away: (quasi-)complete
            # separation, however small the deviance looks.
            separated = True
            converged = False
        elif not converged and dev < 1e-10:
            converged = True
        stats = StructArray(
            ["beta", "se", "t", "p", "covb", "dfe", "resid",
             "fitted", "loglik", "aic", "deviance", "converged",
             "iterations", "link"],
            [[{
                "beta": beta.reshape(-1, 1),
                "se": se.reshape(-1, 1),
                "t": z.reshape(-1, 1),
                "p": pvals.reshape(-1, 1),
                "covb": covb,
                "dfe": np.array([[float(dfe)]]),
                "resid": pearson.reshape(-1, 1),
                "fitted": mu.reshape(-1, 1),
                "loglik": np.array([[ll]]),
                "aic": np.array([[2 * q - 2 * ll]]),
                "deviance": np.array([[dev]]),
                "converged": H["logical_scalar"](converged),
                "iterations": np.array([[float(iterations)]]),
                "link": link,
            }]])
        return multi_out(it, [beta.reshape(-1, 1),
                              np.array([[dev]]), stats])

    return {
        "glmfit2": (glmfit2,
                    "[b, dev, stats] = glmfit2(X, y)  یا  "
                    "glmfit2(X, y, 'binomial', 'Link', 'probit')\n"
                    "رگرسیون لجستیک (GLM دوجمله‌ای) با IRLS و "
                    "نیم‌گام برای یکنوایی درست‌نمایی: y یا 0/1 است یا "
                    "نسبت با 'Weights' شمار کوشش یا [موفقیت کوشش] "
                    "دو ستونی؛ عرض از مبدأ خودکار است مگر "
                    "'Constant','off'. Link یکی از 'logit' "
                    "(پیش‌فرض) و 'probit' و 'cloglog' است. dev "
                    "انحراف و stats دارای beta و se و t و p و covb و "
                    "dfe و resid (پیرسون) و fitted و loglik و aic و "
                    "converged و iterations است؛ جدایی کامل با "
                    "converged=false گزارش می‌شود، نه با ضریب "
                    "بی‌نهایت. (نام glmfit در هسته هست؛ این گونهٔ "
                    "لجستیک glmfit2 است.)\n"
                    "مثال: [b, dev, stats] = glmfit2("
                    "[0;0;0;0;1;1;1;1], [0;0;0;1;1;1;1;0], "
                    "'binomial')",
                    (-1, 3), "آمار و احتمال"),
    }
