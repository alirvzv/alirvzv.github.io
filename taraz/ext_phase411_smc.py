"""Phase 411: smc - sequential Monte Carlo (adaptive tempering).

Particles drawn from the prior (supplied by the caller) are
tempered toward the posterior pi_beta proportional to
prior * likelihood^beta.  Each step raises beta just enough that
the effective sample size stays at a target fraction (bisection on
beta), reweights, resamples systematically, and mutates every
particle with a few random-walk Metropolis steps whose proposal
covariance is the current particle covariance.  The product of
the mean incremental weights is an unbiased estimate of the model
evidence, returned as logEvidence - the quantity plain MCMC
cannot give.
"""
import math


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]
    as_array = H["as_array"]
    multi_out = H["multi_out"]
    StructArray = H["StructArray"]

    def num(x):
        return np.array([[float(x)]])

    def mat(v, what, allow_neg_inf=False):
        try:
            a = as_array(v)
        except EvalError:
            raise EvalError(f"smc: {what} ماتریس عددی است") from None
        if not isinstance(a, np.ndarray) or a.ndim != 2 or a.size == 0 \
                or np.iscomplexobj(a):
            raise EvalError(f"smc: {what} ماتریس عددی حقیقی ناتهی است")
        a = np.asarray(a, dtype=float)
        if allow_neg_inf:
            if np.any(np.isnan(a)) or np.any(a == np.inf):
                raise EvalError(f"smc: {what} نباید NaN یا +Inf باشد")
        elif not np.all(np.isfinite(a)):
            raise EvalError(f"smc: {what} باید متناهی باشد")
        return a

    def scal(v, what):
        a = mat(v, what)
        if a.size != 1:
            raise EvalError(f"smc: {what} اسکالر است")
        return float(a.ravel()[0])

    def smc(it, a):
        if not 3 <= len(a) <= 5:
            raise EvalError(
                "smc سه تا پنج ورودی می‌خواهد: [particles, weights, "
                "logEvidence, info] = smc(logPrior, logLik, "
                "particles0 [, seed, essFrac])")
        log_prior_fun, log_lik_fun = a[0], a[1]
        for fun, what in ((log_prior_fun, "logPrior"),
                          (log_lik_fun, "logLik")):
            if not (isinstance(fun, str)
                    or type(fun).__name__ == "FunctionHandle"):
                raise EvalError(f"smc: {what} دستگیرهٔ تابع است")
        particles = mat(a[2], "particles0").copy()
        n_part, d = particles.shape
        if n_part < 50:
            raise EvalError("smc: دست‌کم 50 ذرهٔ آغازین لازم است")
        seed = scal(a[3], "seed") if len(a) >= 4 else 0.0
        if seed != int(seed) or seed < 0:
            raise EvalError("smc: seed عدد صحیح نامنفی است")
        ess_frac = scal(a[4], "essFrac") if len(a) >= 5 else 0.5
        if not 0.05 < ess_frac < 0.95:
            raise EvalError("smc: essFrac میان 0.05 و 0.95 است")
        rng = np.random.default_rng(int(seed))

        def log_density(fun, what, xv):
            if isinstance(fun, str):
                out = it.call_named(fun, [xv.reshape(-1, 1).copy()], 1)
            else:
                out = it.call_handle(fun, [xv.reshape(-1, 1).copy()], 1)
            arr = mat(out, f"خروجی {what}", allow_neg_inf=True)
            if arr.size != 1:
                raise EvalError(f"smc: {what} اسکالر برمی‌گرداند")
            return float(arr.ravel()[0])

        def log_prior(xv):
            return log_density(log_prior_fun, "logPrior", xv)

        def log_lik(xv):
            return log_density(log_lik_fun, "logLik", xv)

        lp = np.array([log_prior(particles[i]) for i in range(n_part)])
        ll = np.array([log_lik(particles[i]) for i in range(n_part)])
        if not np.all(np.isfinite(lp)) or not np.all(np.isfinite(ll)):
            raise EvalError(
                "smc: logPrior و logLik روی ذره‌های آغازین متناهی "
                "باشند")
        weights = np.full(n_part, 1.0 / n_part)
        beta = 0.0
        log_evidence = 0.0
        beta_path = [0.0]
        ess_path = [float(n_part)]
        mutate_steps = 3

        def ess_of(log_w):
            w = np.exp(log_w - log_w.max())
            w /= w.sum()
            return 1.0 / float(np.sum(w ** 2))

        while beta < 1.0:
            # Largest beta step keeping ESS >= essFrac * N.
            target = ess_frac * n_part
            log_w_full = np.log(weights) + (1.0 - beta) * ll
            if ess_of(log_w_full) >= target:
                beta_new = 1.0
            else:
                lo, hi = beta, 1.0
                for _ in range(60):
                    mid = 0.5 * (lo + hi)
                    if ess_of(np.log(weights)
                              + (mid - beta) * ll) >= target:
                        lo = mid
                    else:
                        hi = mid
                beta_new = lo
                if beta_new - beta < 1e-10:
                    beta_new = min(1.0, beta + 1e-6)
            delta = beta_new - beta
            log_inc = delta * ll
            # Evidence factor: mean incremental weight under the
            # current normalised weights.
            m = log_inc.max()
            log_evidence += m + math.log(
                float(np.sum(weights * np.exp(log_inc - m))))
            log_w = np.log(weights) + log_inc
            log_w -= log_w.max()
            weights = np.exp(log_w)
            weights /= weights.sum()
            beta = beta_new
            beta_path.append(beta)
            ess_path.append(1.0 / float(np.sum(weights ** 2)))
            if beta >= 1.0:
                break
            # Systematic resampling, then MCMC mutation invariant
            # to pi_beta.
            positions = (rng.random() + np.arange(n_part)) / n_part
            cdf = np.cumsum(weights)
            cdf[-1] = 1.0
            idx = np.searchsorted(cdf, positions)
            particles = particles[idx]
            lp = lp[idx]
            ll = ll[idx]
            weights = np.full(n_part, 1.0 / n_part)
            cov = np.cov(particles.T) if d > 1 else \
                np.array([[np.var(particles)]])
            cov = np.atleast_2d(cov)
            cov = cov + (1e-10 + 1e-8 * np.trace(cov) / d) * np.eye(d)
            scale = 2.38 / math.sqrt(d)
            chol = np.linalg.cholesky(cov) * scale
            for _ in range(mutate_steps):
                for i in range(n_part):
                    prop = particles[i] + chol @ rng.standard_normal(d)
                    lp_p = log_prior(prop)
                    ll_p = log_lik(prop)
                    if not (np.isfinite(lp_p) and np.isfinite(ll_p)):
                        continue
                    log_alpha = (lp_p + beta * ll_p) \
                        - (lp[i] + beta * ll[i])
                    if np.log(rng.random()) < min(0.0, log_alpha):
                        particles[i] = prop
                        lp[i] = lp_p
                        ll[i] = ll_p

        mean = weights @ particles
        cen = particles - mean
        cov_post = (cen * weights[:, None]).T @ cen
        row = {
            "mean": mean.reshape(1, -1),
            "sd": np.sqrt(np.diag(cov_post)).reshape(1, -1),
            "logEvidence": num(log_evidence),
            "betaPath": np.array(beta_path).reshape(1, -1),
            "essPath": np.array(ess_path).reshape(1, -1),
            "nSteps": num(len(beta_path) - 1),
            "essFinal": num(ess_path[-1]),
        }
        info = StructArray(list(row), [[row]])
        return multi_out(it, [particles, weights.reshape(-1, 1),
                              num(log_evidence), info])

    help_text = (
        "[particles, weights, logEvidence, info] = smc(logPrior, "
        "logLik, particles0 [, seed, essFrac])\n"
        "مونت‌کارلوی دنباله‌ای با تمپرینگ سازگار: ذره‌های کشیده از "
        "پیشین (particles0، هر سطر یک ذره) پله‌پله به سوی پسین "
        "prior*likelihood^beta می‌روند؛ هر پله beta را تا جایی بالا "
        "می‌برد که اندازهٔ نمونهٔ مؤثر از essFrac*N پایین‌تر نرود، "
        "سپس بازنمونه‌گیری سیستماتیک و جهش متروپلیس با کوواریانس "
        "ذره‌ها انجام می‌شود. حاصل‌ضرب میانگین وزن‌های افزایشی "
        "برآورد بی‌طرف شواهد مدل است (logEvidence)؛ چیزی که MCMC "
        "معمولی نمی‌دهد.\n"
        "مثال: rng(3); p0 = randn(1000, 1); [p, w, logEv, info] = "
        "smc(@(t) -0.5*t(1)^2 - 0.9189, @(t) -0.5*(3-t(1))^2/0.25 "
        "- 0.2258, p0, 42)")
    return {"smc": (smc, help_text, (-1, 4), "آمار و احتمال")}
