"""Phase 351: fitgmdist - Gaussian mixture by EM.

k-means++ (or random) starts, replicates keeping the best negative
log-likelihood, full / diagonal / shared covariance, regularization
of the covariance diagonal, AIC/BIC.  posteriorGMM, clusterGMM and
pdfGMM are the companions.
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
    CellArray = H["CellArray"]

    def err(msg):
        raise EvalError(msg)

    def num(x):
        return np.array([[float(x)]])

    def matrix(name, v, what="X"):
        if text_of(v) is not None:
            err(f"{name}: {what} ماتریس عددی است، نه رشته")
        try:
            a = as_array(v)
        except EvalError:
            err(f"{name}: {what} ماتریس عددی است")
        if not isinstance(a, np.ndarray) or a.ndim != 2 \
                or a.shape[0] == 0 or a.shape[1] == 0:
            err(f"{name}: {what} ماتریس دادهٔ ناتهی است "
                "(هر سطر یک مشاهده)")
        if np.iscomplexobj(a):
            if np.any(a.imag != 0):
                err(f"{name}: {what} باید حقیقی باشد")
            a = a.real
        a = np.asarray(a, dtype=float)
        if not np.all(np.isfinite(a)):
            err(f"{name}: {what} باید متناهی باشد (NaN و Inf نه)")
        return a

    def get_model(name, v, typ):
        if not isinstance(v, StructArray) or v.size != 1 \
                or "ModelType" not in v.fields \
                or v.data[0][0].get("ModelType") != typ:
            err(f"{name}: ورودی نخست مدل {typ} است")
        return v.data[0][0]

    def log_gauss(X, mu, cov):
        p = X.shape[1]
        sign, logdet = np.linalg.slogdet(cov)
        if sign <= 0:
            cov = cov + (1e-9 + 1e-9 * np.trace(cov) / p) * np.eye(p)
            sign, logdet = np.linalg.slogdet(cov)
        cen = X - mu
        sol = np.linalg.solve(cov, cen.T).T
        maha = np.sum(cen * sol, axis=1)
        return -0.5 * (p * np.log(2.0 * np.pi) + logdet + maha)

    def e_step(X, mu, covs, weights):
        k = len(weights)
        logp = np.column_stack([
            np.log(weights[c]) + log_gauss(X, mu[c], covs[c])
            for c in range(k)])
        mx = logp.max(axis=1, keepdims=True)
        lse = mx.ravel() + np.log(np.sum(np.exp(logp - mx), axis=1))
        resp = np.exp(logp - lse[:, None])
        return resp, float(np.sum(lse))

    def fitgmdist(it, a):
        if len(a) < 1:
            err("fitgmdist دست‌کم یک ورودی می‌خواهد: "
                "gm = fitgmdist(X, k)")
        X = matrix("fitgmdist", a[0])
        n, p = X.shape
        rest = list(a[1:])
        k = None
        if rest and text_of(rest[0]) is None:
            try:
                kv = float(scalar(rest[0]))
            except EvalError:
                err("fitgmdist: شمار مؤلفه‌ها k عدد صحیح مثبت است")
            if kv != int(kv) or kv < 1:
                err("fitgmdist: شمار مؤلفه‌ها k عدد صحیح مثبت است")
            k = int(kv)
            rest.pop(0)
        opts = name_value(
            "fitgmdist", rest,
            ["NumComponents", "CovarianceType",
             "RegularizationValue", "Replicates", "MaxIter", "Tol",
             "Seed", "Start"])
        if "NumComponents" in opts:
            if k is not None:
                err("fitgmdist: k یا جایگاهی داده می‌شود یا با "
                    "NumComponents، نه هر دو")
            try:
                kv = float(scalar(opts["NumComponents"]))
            except EvalError:
                err("fitgmdist: NumComponents عدد صحیح مثبت است")
            if kv != int(kv) or kv < 1:
                err("fitgmdist: NumComponents عدد صحیح مثبت است")
            k = int(kv)
        if k is None:
            k = 1
        if k > n:
            err("fitgmdist: شمار مؤلفه‌ها از شمار مشاهده‌ها "
                "بیشتر نیست")
        cov_type = "full"
        if "CovarianceType" in opts:
            t = text_of(opts["CovarianceType"])
            if t is None or t.strip().lower() not in (
                    "full", "diagonal", "diag", "shared"):
                err("fitgmdist: CovarianceType یکی از full، "
                    "diagonal و shared است")
            cov_type = t.strip().lower()
            if cov_type == "diag":
                cov_type = "diagonal"
        reg = 1e-6
        if "RegularizationValue" in opts:
            try:
                reg = float(scalar(opts["RegularizationValue"]))
            except EvalError:
                err("fitgmdist: RegularizationValue عدد نامنفی است")
            if reg < 0:
                err("fitgmdist: RegularizationValue عدد نامنفی است")
        replicates = 3
        if "Replicates" in opts:
            try:
                v = float(scalar(opts["Replicates"]))
            except EvalError:
                err("fitgmdist: Replicates عدد صحیح مثبت است")
            if v != int(v) or v < 1:
                err("fitgmdist: Replicates عدد صحیح مثبت است")
            replicates = int(v)
        max_iter = 500
        if "MaxIter" in opts:
            try:
                v = float(scalar(opts["MaxIter"]))
            except EvalError:
                err("fitgmdist: MaxIter عدد صحیح مثبت است")
            if v != int(v) or v < 1:
                err("fitgmdist: MaxIter عدد صحیح مثبت است")
            max_iter = int(v)
        tol = 1e-6
        if "Tol" in opts:
            try:
                tol = float(scalar(opts["Tol"]))
            except EvalError:
                err("fitgmdist: Tol عدد مثبت است")
            if not tol > 0:
                err("fitgmdist: Tol عدد مثبت است")
        seed = 0
        if "Seed" in opts:
            try:
                v = float(scalar(opts["Seed"]))
            except EvalError:
                err("fitgmdist: Seed عدد صحیح نامنفی است")
            if v != int(v) or v < 0:
                err("fitgmdist: Seed عدد صحیح نامنفی است")
            seed = int(v)
        start = "plus"
        if "Start" in opts:
            t = text_of(opts["Start"])
            if t is None or t.strip().lower() not in (
                    "plus", "random"):
                err("fitgmdist: Start یا 'plus' است یا 'random'")
            start = t.strip().lower()
        rng = np.random.default_rng(seed)
        base_cov = np.cov(X.T) if n > 1 else np.eye(p)
        if p == 1:
            base_cov = np.atleast_2d(base_cov)
        if not np.all(np.isfinite(base_cov)):
            base_cov = np.eye(p)

        def init_means():
            if start == "random" or k == 1:
                idx = rng.choice(n, size=k, replace=False)
                return X[idx].copy()
            # k-means++ seeding
            centers = [X[rng.integers(n)]]
            d2 = np.sum((X - centers[0]) ** 2, axis=1)
            for _ in range(1, k):
                total = d2.sum()
                if total <= 0:
                    centers.append(X[rng.integers(n)])
                else:
                    centers.append(
                        X[rng.choice(n, p=d2 / total)])
                d2 = np.minimum(
                    d2, np.sum((X - centers[-1]) ** 2, axis=1))
            return np.array(centers)

        def shape_cov(cov):
            cov = (cov + cov.T) / 2.0
            if cov_type == "diagonal":
                cov = np.diag(np.diag(cov))
            return cov + reg * np.eye(p)

        def run_em():
            mu = init_means()
            covs = [shape_cov(base_cov.copy()) for _ in range(k)]
            weights = np.full(k, 1.0 / k)
            resp, ll = e_step(X, mu, covs, weights)
            converged = False
            iters = 0
            for iters in range(1, max_iter + 1):
                Nk = resp.sum(axis=0)
                if np.any(Nk < 1e-10):
                    # Revive an empty component at the worst point.
                    worst = int(np.argmin(resp.max(axis=1)))
                    dead = int(np.argmin(Nk))
                    mu[dead] = X[worst]
                    covs[dead] = shape_cov(base_cov.copy())
                    Nk[dead] = 1.0
                weights = Nk / n
                mu = (resp.T @ X) / Nk[:, None]
                if cov_type == "shared":
                    pooled = np.zeros((p, p))
                    for c in range(k):
                        cen = X - mu[c]
                        pooled += (resp[:, c][:, None] * cen).T @ cen
                    shared = shape_cov(pooled / n)
                    covs = [shared.copy() for _ in range(k)]
                else:
                    for c in range(k):
                        cen = X - mu[c]
                        cov = ((resp[:, c][:, None] * cen).T @ cen) \
                            / Nk[c]
                        covs[c] = shape_cov(cov)
                resp, ll_new = e_step(X, mu, covs, weights)
                if abs(ll_new - ll) < tol * (1.0 + abs(ll_new)):
                    ll = ll_new
                    converged = True
                    break
                ll = ll_new
            return mu, covs, weights, -ll, converged, iters

        best = None
        for _ in range(replicates):
            result = run_em()
            if best is None or result[3] < best[3]:
                best = result
        mu, covs, weights, nll, converged, iters = best
        if cov_type == "full":
            cov_par = k * p * (p + 1) // 2
        elif cov_type == "diagonal":
            cov_par = k * p
        else:
            cov_par = p * (p + 1) // 2
        npar = k * p + (k - 1) + cov_par
        fields = {
            "ModelType": "fitgmdist",
            "Mu": mu,
            "Sigma": CellArray([[c] for c in covs]),
            "ComponentProportion": weights.reshape(1, -1),
            "CovarianceType": cov_type,
            "NumComponents": num(k),
            "NegativeLogLikelihood": num(nll),
            "AIC": num(2.0 * nll + 2.0 * npar),
            "BIC": num(2.0 * nll + npar * np.log(n)),
            "Converged": H["logical_scalar"](converged),
            "NumIterations": num(iters),
            "NumObservations": num(n),
            "NumPredictors": num(p),
        }
        return StructArray(list(fields), [[fields]])

    def model_params(name, v, xnew):
        d = get_model(name, v, "fitgmdist")
        p = int(float(np.asarray(d["NumPredictors"]).ravel()[0]))
        Xnew = matrix(name, xnew, "Xnew")
        if Xnew.shape[1] != p:
            if Xnew.size == p:
                Xnew = Xnew.reshape(1, p)
            elif p == 1 and Xnew.shape[0] == 1:
                Xnew = Xnew.reshape(-1, 1)
            else:
                err(f"{name}: شمار ستون‌های Xnew با مدل نمی‌خواند")
        mu = np.asarray(d["Mu"], dtype=float)
        covs = [np.asarray(row[0], dtype=float)
                for row in d["Sigma"].data]
        weights = np.asarray(d["ComponentProportion"],
                             dtype=float).ravel()
        return Xnew, mu, covs, weights

    def posterior_gmm(it, a):
        if len(a) != 2:
            err("posteriorGMM دو ورودی می‌خواهد: "
                "[post, loglik] = posteriorGMM(gm, Xnew)")
        Xnew, mu, covs, weights = model_params(
            "posteriorGMM", a[0], a[1])
        resp, _ = e_step(Xnew, mu, covs, weights)
        k = len(weights)
        logp = np.column_stack([
            np.log(weights[c]) + log_gauss(Xnew, mu[c], covs[c])
            for c in range(k)])
        mx = logp.max(axis=1, keepdims=True)
        ll = (mx.ravel()
              + np.log(np.sum(np.exp(logp - mx), axis=1)))
        return multi_out(it, [resp, ll.reshape(-1, 1)])

    def cluster_gmm(it, a):
        if len(a) != 2:
            err("clusterGMM دو ورودی می‌خواهد: "
                "idx = clusterGMM(gm, Xnew)")
        Xnew, mu, covs, weights = model_params(
            "clusterGMM", a[0], a[1])
        resp, _ = e_step(Xnew, mu, covs, weights)
        return (np.argmax(resp, axis=1).astype(float) + 1) \
            .reshape(-1, 1)

    def pdf_gmm(it, a):
        if len(a) != 2:
            err("pdfGMM دو ورودی می‌خواهد: y = pdfGMM(gm, Xnew)")
        Xnew, mu, covs, weights = model_params(
            "pdfGMM", a[0], a[1])
        k = len(weights)
        logp = np.column_stack([
            np.log(weights[c]) + log_gauss(Xnew, mu[c], covs[c])
            for c in range(k)])
        mx = logp.max(axis=1, keepdims=True)
        ll = mx.ravel() + np.log(np.sum(np.exp(logp - mx), axis=1))
        return np.exp(ll).reshape(-1, 1)

    cat = "یادگیری ماشین"
    return {
        "fitgmdist": (fitgmdist,
                      "gm = fitgmdist(X, k, 'CovarianceType', "
                      "'diagonal')\n"
                      "آمیختهٔ گاوسی با EM: k مؤلفه، CovarianceType "
                      "یکی از full (پیش‌فرض)، diagonal و shared "
                      "است؛ RegularizationValue به قطر کوواریانس "
                      "افزوده می‌شود، Replicates آغازهای k-means++ "
                      "(Start برابر 'plus' یا 'random') را با Seed "
                      "تکرارپذیر می‌آزماید و بهترین درست‌نمایی "
                      "می‌ماند. مدل Mu و Sigma و "
                      "ComponentProportion و "
                      "NegativeLogLikelihood و AIC و BIC و "
                      "Converged دارد؛ همراهان posteriorGMM و "
                      "clusterGMM و pdfGMM هستند.\n"
                      "مثال: gm = fitgmdist([0;0.2;-0.2;9.8;10;"
                      "10.2], 2); idx = clusterGMM(gm, [0;10])",
                      (-1, 1), cat),
        "posteriorGMM": (posterior_gmm,
                         "[post, loglik] = posteriorGMM(gm, Xnew)\n"
                         "احتمال پسین هر مؤلفه برای هر سطر Xnew "
                         "(سطرها جمعشان 1) و لگاریتم چگالی آمیخته.\n"
                         "مثال: gm = fitgmdist([0;0.2;9.8;10], 2); "
                         "post = posteriorGMM(gm, 0)",
                         (2, 2), cat),
        "clusterGMM": (cluster_gmm,
                       "idx = clusterGMM(gm, Xnew)\n"
                       "شمارهٔ مؤلفهٔ محتمل‌تر برای هر سطر Xnew "
                       "(از 1).\n"
                       "مثال: gm = fitgmdist([0;0.2;9.8;10], 2); "
                       "idx = clusterGMM(gm, 10)",
                       (2, 1), cat),
        "pdfGMM": (pdf_gmm,
                   "y = pdfGMM(gm, Xnew)\n"
                   "چگالی آمیختهٔ گاوسی در هر سطر Xnew.\n"
                   "مثال: gm = fitgmdist([0;0.2;9.8;10], 2); "
                   "y = pdfGMM(gm, 0)",
                   (2, 1), cat),
    }
