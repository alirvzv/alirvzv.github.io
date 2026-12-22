"""Phase 293: gmmfit - Gaussian mixture model by EM.

Named gmmfit because a parallel campaign worker registered
'fitgmdist' (phase 351) while this phase was being built.

Replacement topic: the requested names 'mvnrnd'/'mvnpdf' already
exist in mr.BUILTINS.  EM with k-means++ style seeding, multiple
replicates keeping the best log-likelihood, full / diagonal /
spherical covariances, regularisation against singular components,
posterior responsibilities, and AIC/BIC for choosing K.
"""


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

    def num(x):
        return np.array([[float(x)]])

    def gmmfit(it, a):
        if len(a) < 2:
            err("gmmfit دو ورودی می‌خواهد: [weights, mu, Sigma, "
                "info] = gmmfit(X, K)")
        if text_of(a[0]) is not None:
            err("gmmfit: X ماتریس دادهٔ عددی است، نه رشته")
        X = as_array(a[0])
        if not isinstance(X, np.ndarray) or X.ndim != 2 \
                or X.size == 0:
            err("gmmfit: X ماتریس دوبعدی ناتهی است")
        if np.iscomplexobj(X):
            if np.any(X.imag != 0):
                err("gmmfit: X باید حقیقی باشد")
            X = X.real
        X = X.astype(float)
        if not np.all(np.isfinite(X)):
            err("gmmfit: داده‌ها باید متناهی باشند")
        n, p = X.shape
        try:
            kf = float(scalar(a[1]))
        except EvalError:
            err("gmmfit: K شمار مؤلفه‌ها، عدد صحیح مثبت است")
        if kf != int(kf) or kf < 1:
            err("gmmfit: K عدد صحیح مثبت است")
        K = int(kf)
        if K > n:
            err("gmmfit: K از شمار مشاهده‌ها بیشتر نمی‌شود")
        opts = name_value("gmmfit", list(a[2:]),
                          ["CovarianceType", "Regularization",
                           "Replicates", "Seed", "MaxIter", "Tol"])
        cov_type = "full"
        if "CovarianceType" in opts:
            t = text_of(opts["CovarianceType"])
            if t is None or t.strip().lower() not in (
                    "full", "diagonal", "spherical"):
                err("gmmfit: CovarianceType یکی از 'full' و "
                    "'diagonal' و 'spherical' است")
            cov_type = t.strip().lower()
        reg, reps, seed, max_iter, tol = 1e-6, 3, 0, 500, 1e-8
        for key, lo, integer in (("Regularization", 0.0, False),
                                 ("Replicates", 1, True),
                                 ("Seed", None, True),
                                 ("MaxIter", 1, True),
                                 ("Tol", 0.0, False)):
            if key in opts:
                try:
                    v = float(scalar(opts[key]))
                except EvalError:
                    err(f"gmmfit: {key} عدد اسکالر است")
                if not np.isfinite(v) or (integer and v != int(v)) \
                        or (lo is not None and v < lo):
                    err(f"gmmfit: {key} مقدار معتبر ندارد")
                if key == "Regularization":
                    reg = v
                elif key == "Replicates":
                    reps = int(v)
                elif key == "Seed":
                    seed = int(v)
                elif key == "MaxIter":
                    max_iter = int(v)
                else:
                    if v == 0:
                        err("gmmfit: Tol باید مثبت باشد")
                    tol = v
        rng = np.random.default_rng(seed)
        overall_cov = np.cov(X.T) if p > 1 else \
            np.array([[X.var(ddof=1)]])
        if p == 1:
            overall_cov = overall_cov.reshape(1, 1)

        def shape_cov(C):
            if cov_type == "full":
                return (C + C.T) / 2 + reg * np.eye(p)
            if cov_type == "diagonal":
                return np.diag(np.maximum(np.diag(C), 0.0) + reg)
            return np.eye(p) * (max(np.trace(C) / p, 0.0) + reg)

        def log_gauss(mu, Sigma):
            # n x K log densities.
            out = np.zeros((n, K))
            for c in range(K):
                C = Sigma[:, :, c]
                sign, logdet = np.linalg.slogdet(C)
                if sign <= 0:
                    return None
                sol = np.linalg.solve(C, (X - mu[c]).T).T
                maha = np.sum((X - mu[c]) * sol, axis=1)
                out[:, c] = -0.5 * (p * np.log(2 * np.pi)
                                    + logdet + maha)
            return out

        def run_once():
            # k-means++ seeding of the means.
            mu = np.zeros((K, p))
            mu[0] = X[rng.integers(n)]
            d2 = np.sum((X - mu[0]) ** 2, axis=1)
            for c in range(1, K):
                if d2.sum() <= 0:
                    mu[c] = X[rng.integers(n)]
                else:
                    mu[c] = X[rng.choice(n, p=d2 / d2.sum())]
                d2 = np.minimum(d2, np.sum((X - mu[c]) ** 2, axis=1))
            Sigma = np.zeros((p, p, K))
            for c in range(K):
                Sigma[:, :, c] = shape_cov(overall_cov)
            weights = np.full(K, 1.0 / K)
            prev_ll = -np.inf
            resp = np.full((n, K), 1.0 / K)
            ll = -np.inf
            iters = 0
            for iters in range(1, max_iter + 1):
                lg = log_gauss(mu, Sigma)
                if lg is None:
                    return None
                lw = lg + np.log(np.maximum(weights, 1e-300))
                mx = lw.max(axis=1, keepdims=True)
                lse = mx + np.log(np.exp(lw - mx).sum(
                    axis=1, keepdims=True))
                ll = float(lse.sum())
                resp = np.exp(lw - lse)
                if abs(ll - prev_ll) < tol * max(1.0, abs(ll)):
                    prev_ll = ll
                    break
                prev_ll = ll
                Nk = resp.sum(axis=0)
                if np.any(Nk < 1e-8):
                    # Reinstate a dead component on a random point.
                    dead = int(np.argmin(Nk))
                    mu[dead] = X[rng.integers(n)]
                    Sigma[:, :, dead] = shape_cov(overall_cov)
                    Nk[dead] = 1.0
                    resp[:, dead] = 0.0
                weights = Nk / n
                mu = (resp.T @ X) / Nk[:, None]
                for c in range(K):
                    Xc = X - mu[c]
                    C = (Xc * resp[:, c:c + 1]).T @ Xc / Nk[c]
                    Sigma[:, :, c] = shape_cov(C)
            return weights, mu, Sigma, resp, ll, iters

        best = None
        for _ in range(reps):
            out = run_once()
            if out is not None and (best is None
                                    or out[4] > best[4]):
                best = out
        if best is None:
            err("gmmfit: کوواریانس مؤلفه‌ها تکین شد؛ "
                "Regularization را بیشتر کنید")
        weights, mu, Sigma, resp, ll, iters = best
        # Sort components by decreasing weight for stable output.
        order = np.argsort(weights)[::-1]
        weights, mu = weights[order], mu[order]
        Sigma = Sigma[:, :, order]
        resp = resp[:, order]
        if cov_type == "full":
            npar = (K - 1) + K * p + K * p * (p + 1) // 2
        elif cov_type == "diagonal":
            npar = (K - 1) + K * p + K * p
        else:
            npar = (K - 1) + K * p + K
        info = StructArray(
            ["loglik", "aic", "bic", "posterior", "cluster",
             "iterations", "covarianceType", "nParams"],
            [[{
                "loglik": num(ll),
                "aic": num(-2 * ll + 2 * npar),
                "bic": num(-2 * ll + npar * np.log(n)),
                "posterior": resp,
                "cluster": (np.argmax(resp, axis=1) + 1)
                           .astype(float).reshape(-1, 1),
                "iterations": num(iters),
                "covarianceType": cov_type,
                "nParams": num(npar),
            }]])
        return multi_out(it, [weights.reshape(-1, 1), mu, Sigma, info])

    return {"gmmfit": (
        gmmfit,
        "[weights, mu, Sigma, info] = gmmfit(X, K, "
        "'CovarianceType', 'full', 'Seed', 0)\n"
        "برازش مدل آمیختهٔ گاوسی K مؤلفه‌ای با الگوریتم EM و چند "
        "شروع (بهترین درست‌نمایی نگه داشته می‌شود): weights وزن‌ها "
        "(نزولی)، mu میانگین‌ها و Sigma کوواریانس‌ها به صورت "
        "p در p در K است. CovarianceType یکی از 'full' و 'diagonal' "
        "و 'spherical' و Regularization منظم‌سازی ضدتکین است. info "
        "دارای loglik و aic و bic و posterior و cluster است.\n"
        "مثال: [w, mu, Sigma, info] = gmmfit([0 0; 0.2 0.1; "
        "-0.1 0.2; 5 5; 5.2 4.9; 4.8 5.1], 2)",
        (-1, 4), "آمار و احتمال")}
