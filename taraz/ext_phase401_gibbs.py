"""Phase 401: gibbs - Gibbs sampler for Bayesian linear regression.

Conjugate model y = X beta + eps, eps ~ N(0, sigma2 I), with
beta ~ N(0, tau2 I) and sigma2 ~ InvGamma(a0, b0).  Each sweep draws
beta | sigma2, y from its Gaussian full conditional and then
sigma2 | beta, y from its inverse-gamma full conditional, so every
draw is exact (no rejection).  Defaults tau2=100, a0=b0=0.01 are
weakly informative.
"""


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]
    as_array = H["as_array"]
    multi_out = H["multi_out"]
    StructArray = H["StructArray"]

    def num(x):
        return np.array([[float(x)]])

    def mat(v, what):
        try:
            a = as_array(v)
        except EvalError:
            raise EvalError(f"gibbs: {what} ماتریس عددی است") from None
        if not isinstance(a, np.ndarray) or a.ndim != 2 or a.size == 0 \
                or np.iscomplexobj(a):
            raise EvalError(f"gibbs: {what} ماتریس عددی حقیقی ناتهی است")
        a = np.asarray(a, dtype=float)
        if not np.all(np.isfinite(a)):
            raise EvalError(f"gibbs: {what} باید متناهی باشد")
        return a

    def scal(v, what):
        a = mat(v, what)
        if a.size != 1:
            raise EvalError(f"gibbs: {what} اسکالر است")
        return float(a.ravel()[0])

    def gibbs(it, a):
        if not 3 <= len(a) <= 7:
            raise EvalError(
                "gibbs سه تا هفت ورودی می‌خواهد: [beta, sigma, info] = "
                "gibbs(X, y, nIter [, seed, burnIn, tau2])")
        X = mat(a[0], "X")
        yv = mat(a[1], "y")
        if min(yv.shape) != 1:
            raise EvalError("gibbs: y بردار پاسخ است")
        y = yv.ravel()
        n, p = X.shape
        if len(y) != n:
            raise EvalError("gibbs: شمار سطرهای X و طول y برابر نیست")
        if n <= p:
            raise EvalError("gibbs: مشاهده‌ها از پارامترها بیشتر باشند")
        n_iter_f = scal(a[2], "nIter")
        if n_iter_f != int(n_iter_f) or not 10 <= n_iter_f <= 1000000:
            raise EvalError("gibbs: nIter عدد صحیح میان 10 و 1000000 است")
        n_iter = int(n_iter_f)
        seed = scal(a[3], "seed") if len(a) >= 4 else 0.0
        if seed != int(seed) or seed < 0:
            raise EvalError("gibbs: seed عدد صحیح نامنفی است")
        burn_f = scal(a[4], "burnIn") if len(a) >= 5 else 0.0
        if burn_f != int(burn_f) or burn_f < 0:
            raise EvalError("gibbs: burnIn عدد صحیح نامنفی است")
        burn = int(burn_f)
        tau2 = scal(a[5], "tau2") if len(a) >= 6 else 100.0
        if tau2 <= 0:
            raise EvalError("gibbs: tau2 واریانس پیشین beta و مثبت است")
        # Optional seventh input: prior shape/scale packed as [a0 b0].
        a0 = b0 = 0.01
        if len(a) == 7:
            ab = mat(a[6], "[a0 b0]").ravel()
            if len(ab) != 2 or np.any(ab <= 0):
                raise EvalError("gibbs: ورودی هفتم [a0 b0] با هر دو مثبت است")
            a0, b0 = float(ab[0]), float(ab[1])

        rng = np.random.default_rng(int(seed))
        XtX = X.T @ X
        Xty = X.T @ y
        # Eigendecomposition of XtX makes every beta draw O(p^2):
        # with XtX = Q diag(lam) Q', the conditional covariance
        # (XtX/sigma2 + I/tau2)^-1 is Q diag(v) Q' with
        # v = 1/(lam/sigma2 + 1/tau2), and the mean is
        # Q (v * (Q' Xty) / sigma2).
        lam, Q = np.linalg.eigh(XtX)
        lam = np.maximum(lam, 0.0)
        q_xty = Q.T @ Xty
        # Start at the ridge estimate and residual variance.
        beta = Q @ (q_xty / (lam + 1.0 / tau2))
        resid = y - X @ beta
        sigma2 = max(float(resid @ resid) / max(n - p, 1), 1e-12)

        beta_samples = np.empty((n_iter, p))
        sigma_samples = np.empty(n_iter)
        for sweep in range(burn + n_iter):
            # beta | sigma2, y ~ N(m, V) via the eigenbasis.
            v = 1.0 / (lam / sigma2 + 1.0 / tau2)
            mean = Q @ (v * q_xty / sigma2)
            beta = mean + Q @ (np.sqrt(v) * rng.standard_normal(p))
            # sigma2 | beta, y ~ InvGamma(a0 + n/2, b0 + RSS/2),
            # drawn as 1 / Gamma(shape, 1/scale).
            rss = float(np.sum((y - X @ beta) ** 2))
            shape = a0 + 0.5 * n
            scale = b0 + 0.5 * rss
            sigma2 = 1.0 / rng.gamma(shape, 1.0 / scale)
            if sweep >= burn:
                beta_samples[sweep - burn] = beta
                sigma_samples[sweep - burn] = np.sqrt(sigma2)

        # Effective sample size per coefficient (initial positive
        # autocorrelation sequence, Geyer) as a mixing diagnostic.
        def ess(x):
            x = x - x.mean()
            var = float(x @ x) / len(x)
            if var <= 0:
                return float(len(x))
            total = 1.0
            lag = 1
            while lag + 1 < len(x):
                r1 = float(x[:-lag] @ x[lag:]) / (len(x) * var)
                r2 = float(x[:-(lag + 1)] @ x[lag + 1:]) / (len(x) * var)
                if r1 + r2 <= 0:
                    break
                total += 2.0 * (r1 + r2)
                lag += 2
            return float(min(len(x), len(x) / max(total, 1e-9)))

        ess_beta = np.array([ess(beta_samples[:, j]) for j in range(p)])
        row = {
            "betaMean": beta_samples.mean(axis=0).reshape(1, -1),
            "betaSd": beta_samples.std(axis=0, ddof=1).reshape(1, -1),
            "sigmaMean": num(sigma_samples.mean()),
            "sigmaSd": num(sigma_samples.std(ddof=1)),
            "ess": ess_beta.reshape(1, -1),
            "nIter": num(n_iter),
            "burnIn": num(burn),
        }
        info = StructArray(list(row), [[row]])
        return multi_out(it, [beta_samples,
                              sigma_samples.reshape(-1, 1), info])

    help_text = (
        "[beta, sigma, info] = gibbs(X, y, nIter [, seed, burnIn, tau2])\n"
        "نمونه‌برداری گیبس رگرسیون خطی بیزی: پیشین beta ~ N(0, tau2*I) "
        "و sigma2 ~ InvGamma(0.01, 0.01)؛ هر گام beta و sigma را از "
        "توزیع شرطی کامل دقیقشان می‌کشد، پس پذیرش و رد در کار نیست. "
        "beta ماتریس nIter در p نمونه‌ها، sigma بردار انحراف معیار "
        "نویز و info میانگین و انحراف پسین و اندازهٔ نمونهٔ مؤثر "
        "(ess) هر ضریب است. seed نتیجه را تکرارپذیر می‌کند.\n"
        "مثال: X = [ones(5,1) (1:5)']; y = [1.1; 2.9; 5.2; 6.8; 9.1]; "
        "[beta, sigma, info] = gibbs(X, y, 2000, 42, 500)")
    return {"gibbs": (gibbs, help_text, (-1, 3), "آمار و احتمال")}
