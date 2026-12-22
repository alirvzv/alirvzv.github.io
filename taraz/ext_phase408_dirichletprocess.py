"""Phase 408: dirichletprocess - Dirichlet process Gaussian mixture.

Chinese-restaurant-process Gibbs sampler (Neal's algorithm with
auxiliary parameters, so the cluster count is unbounded): each
observation joins an existing cluster with probability
proportional to its occupancy times the Gaussian likelihood under
that cluster's parameters, or a new cluster with probability
proportional to alpha times the prior predictive.  Cluster
parameters (mu, sigma2) have a Normal-Inverse-Gamma base measure
centred on the data mean with weak strength, and are resampled
from their conjugate posterior each sweep.  Labels are reported
for the final sweep, relabelled by first appearance; info carries
the posterior mean cluster count over the kept sweeps.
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

    def mat(v, what):
        try:
            a = as_array(v)
        except EvalError:
            raise EvalError(
                f"dirichletprocess: {what} ماتریس عددی است") from None
        if not isinstance(a, np.ndarray) or a.ndim != 2 or a.size == 0 \
                or np.iscomplexobj(a):
            raise EvalError(
                f"dirichletprocess: {what} ماتریس عددی حقیقی "
                "ناتهی است")
        a = np.asarray(a, dtype=float)
        if not np.all(np.isfinite(a)):
            raise EvalError(
                f"dirichletprocess: {what} باید متناهی باشد")
        return a

    def scal(v, what):
        a = mat(v, what)
        if a.size != 1:
            raise EvalError(f"dirichletprocess: {what} اسکالر است")
        return float(a.ravel()[0])

    def dirichletprocess(it, a):
        if not 1 <= len(a) <= 5:
            raise EvalError(
                "dirichletprocess یک تا پنج ورودی می‌خواهد: "
                "[labels, means, info] = dirichletprocess(y "
                "[, alpha, nIter, seed, burnIn])")
        yv = mat(a[0], "y")
        if min(yv.shape) != 1:
            raise EvalError("dirichletprocess: y بردار داده است")
        y = yv.ravel()
        n = len(y)
        if n < 4:
            raise EvalError("dirichletprocess: دست‌کم چهار داده لازم است")
        alpha = scal(a[1], "alpha") if len(a) >= 2 else 1.0
        if alpha <= 0:
            raise EvalError(
                "dirichletprocess: alpha تمرکز فرایند و مثبت است")
        n_iter_f = scal(a[2], "nIter") if len(a) >= 3 else 1000.0
        if n_iter_f != int(n_iter_f) or not 10 <= n_iter_f <= 100000:
            raise EvalError(
                "dirichletprocess: nIter عدد صحیح میان 10 و 100000 است")
        n_iter = int(n_iter_f)
        seed = scal(a[3], "seed") if len(a) >= 4 else 0.0
        if seed != int(seed) or seed < 0:
            raise EvalError(
                "dirichletprocess: seed عدد صحیح نامنفی است")
        burn_f = scal(a[4], "burnIn") if len(a) >= 5 else 0.0
        if burn_f != int(burn_f) or burn_f < 0:
            raise EvalError(
                "dirichletprocess: burnIn عدد صحیح نامنفی است")
        burn = int(burn_f)

        rng = np.random.default_rng(int(seed))
        # Base measure NIG(mu0, kappa0, a0, b0): weak, data-scaled.
        mu0 = float(y.mean())
        var_y = float(np.var(y)) or 1.0
        # Weak on location (kappa0 small, so a cluster far from
        # mu0 is not penalised).  The sigma2 base is centred on a
        # within-cluster scale from the shorth (narrowest window
        # holding half the data): the total variance is far too
        # diffuse for separated clusters, and a scale tied to it
        # splits one tight cluster into many.
        kappa0, a0 = 0.01, 3.0
        ys = np.sort(y)
        half = max(2, n // 2)
        shorth = float(np.min(ys[half - 1:] - ys[:n - half + 1]))
        s2_0 = max((0.5 * shorth) ** 2, 1e-12)
        b0 = s2_0 * (a0 - 1.0)

        def draw_params(members):
            m = len(members)
            if m == 0:
                kappa_n, mu_n, a_n, b_n = kappa0, mu0, a0, b0
            else:
                ybar = float(members.mean())
                kappa_n = kappa0 + m
                mu_n = (kappa0 * mu0 + m * ybar) / kappa_n
                a_n = a0 + 0.5 * m
                b_n = b0 + 0.5 * float(np.sum((members - ybar) ** 2)) \
                    + 0.5 * kappa0 * m * (ybar - mu0) ** 2 / kappa_n
            sigma2 = 1.0 / rng.gamma(a_n, 1.0 / b_n)
            mu = rng.normal(mu_n, math.sqrt(sigma2 / kappa_n))
            return mu, sigma2

        def log_pred_new(yi):
            # Student-t prior predictive of one point under the NIG
            # base: t_{2 a0}(mu0, b0 (kappa0+1) / (a0 kappa0)).
            df = 2 * a0
            scale2 = b0 * (kappa0 + 1.0) / (a0 * kappa0)
            z = (yi - mu0) ** 2 / (df * scale2)
            return (math.lgamma(0.5 * (df + 1))
                    - math.lgamma(0.5 * df)
                    - 0.5 * math.log(df * math.pi * scale2)
                    - 0.5 * (df + 1) * math.log1p(z))

        # Start from one cluster holding everything.
        labels = np.zeros(n, dtype=int)
        params = [draw_params(y)]
        k_trace = []
        for sweep in range(burn + n_iter):
            for i in range(n):
                k_old = labels[i]
                counts = np.bincount(labels,
                                     minlength=len(params)).astype(float)
                counts[k_old] -= 1
                log_w = []
                for k in range(len(params)):
                    if counts[k] <= 0:
                        log_w.append(-np.inf)
                        continue
                    mu_k, s2_k = params[k]
                    log_w.append(math.log(counts[k])
                                 - 0.5 * math.log(2 * math.pi * s2_k)
                                 - 0.5 * (y[i] - mu_k) ** 2 / s2_k)
                log_w.append(math.log(alpha) + log_pred_new(y[i]))
                log_w = np.array(log_w)
                log_w -= log_w.max()
                w = np.exp(log_w)
                w /= w.sum()
                choice = int(rng.choice(len(w), p=w))
                if choice == len(params):
                    params.append(draw_params(np.array([y[i]])))
                    labels[i] = choice
                else:
                    labels[i] = choice
                # Drop emptied clusters and compact the labels.
                present = sorted(set(labels.tolist()))
                if len(present) != len(params):
                    remap = {old: new for new, old in enumerate(present)}
                    labels = np.array([remap[v] for v in labels])
                    params = [params[old] for old in present]
            # Resample every cluster's parameters from its posterior.
            params = [draw_params(y[labels == k])
                      for k in range(len(params))]
            if sweep >= burn:
                k_trace.append(len(params))

        # Relabel by first appearance for a stable report.
        order = []
        for v in labels:
            if v not in order:
                order.append(v)
        remap = {old: new + 1 for new, old in enumerate(order)}
        labels_out = np.array([remap[v] for v in labels], dtype=float)
        means = np.array([params[old][0] for old in order])
        sds = np.array([math.sqrt(params[old][1]) for old in order])
        sizes = np.array([float(np.sum(labels == old))
                          for old in order])
        row = {
            "nClusters": num(len(order)),
            "meanClusters": num(np.mean(k_trace)),
            "clusterSd": sds.reshape(1, -1),
            "clusterSizes": sizes.reshape(1, -1),
            "weights": (sizes / n).reshape(1, -1),
            "alpha": num(alpha),
            "nIter": num(n_iter),
            "burnIn": num(burn),
        }
        info = StructArray(list(row), [[row]])
        return multi_out(it, [labels_out.reshape(-1, 1),
                              means.reshape(1, -1), info])

    help_text = (
        "[labels, means, info] = dirichletprocess(y [, alpha, "
        "nIter, seed, burnIn])\n"
        "آمیختهٔ فرایند دیریکله برای دادهٔ یک‌بعدی: نمونه‌برداری "
        "گیبس رستوران چینی که در آن هر داده با احتمال متناسب با "
        "جمعیت خوشه و درست‌نمایی گاوسی‌اش به خوشه‌ای موجود می‌پیوندد "
        "یا با احتمال متناسب با alpha خوشه‌ای تازه می‌سازد؛ شمار "
        "خوشه‌ها از پیش ثابت نیست و از داده برمی‌خیزد. labels برچسب "
        "گام پایانی (از 1)، means میانگین خوشه‌ها و info میانگین "
        "پسین شمار خوشه‌ها و اندازه و وزن هر خوشه است.\n"
        "مثال: y = [-0.2; 0.1; 0; 0.3; 9.8; 10.2; 10.1; 9.9]; "
        "[lab, mu, info] = dirichletprocess(y, 1, 1000, 42, 500)")
    return {"dirichletprocess": (dirichletprocess, help_text,
                                 (-1, 3), "آمار و احتمال")}
