"""Phase 410: abc - approximate Bayesian computation (rejection).

Likelihood-free inference: draw theta from the prior (priorFun),
simulate summary statistics (simFun), and keep the draws whose
simulated summary is closest to the observed summary.  Keeping is
by quantile - the closest keepFrac of nSim simulations - so the
tolerance epsilon is data-driven and reported in info.  Distance
is Euclidean after scaling each summary component by its MAD over
all simulations, which keeps components on comparable scales.
Randomness inside priorFun/simFun belongs to the caller (seed it
with rng); the seed argument fixes only tie-breaking here.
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
            raise EvalError(f"abc: {what} ماتریس عددی است") from None
        if not isinstance(a, np.ndarray) or a.ndim != 2 or a.size == 0 \
                or np.iscomplexobj(a):
            raise EvalError(f"abc: {what} ماتریس عددی حقیقی ناتهی است")
        a = np.asarray(a, dtype=float)
        if not np.all(np.isfinite(a)):
            raise EvalError(f"abc: {what} باید متناهی باشد")
        return a

    def scal(v, what):
        a = mat(v, what)
        if a.size != 1:
            raise EvalError(f"abc: {what} اسکالر است")
        return float(a.ravel()[0])

    def abc(it, a):
        if not 4 <= len(a) <= 6:
            raise EvalError(
                "abc چهار تا شش ورودی می‌خواهد: [theta, dist, info] "
                "= abc(priorFun, simFun, obsSummary, nSim "
                "[, keepFrac, seed])")
        prior_fun, sim_fun = a[0], a[1]
        for fun, what in ((prior_fun, "priorFun"), (sim_fun, "simFun")):
            if not (isinstance(fun, str)
                    or type(fun).__name__ == "FunctionHandle"):
                raise EvalError(
                    f"abc: {what} دستگیرهٔ تابع است")
        obs_v = mat(a[2], "obsSummary")
        if min(obs_v.shape) != 1:
            raise EvalError("abc: obsSummary بردار آمارهٔ مشاهده‌شده است")
        obs = obs_v.ravel()
        n_sim_f = scal(a[3], "nSim")
        if n_sim_f != int(n_sim_f) or not 100 <= n_sim_f <= 1000000:
            raise EvalError("abc: nSim عدد صحیح میان 100 و 1000000 است")
        n_sim = int(n_sim_f)
        keep_frac = scal(a[4], "keepFrac") if len(a) >= 5 else 0.01
        if not 0 < keep_frac <= 0.5:
            raise EvalError("abc: keepFrac کسری میان صفر و 0.5 است")
        seed = scal(a[5], "seed") if len(a) >= 6 else 0.0
        if seed != int(seed) or seed < 0:
            raise EvalError("abc: seed عدد صحیح نامنفی است")

        def call(fun, args):
            if isinstance(fun, str):
                return it.call_named(fun, args, 1)
            return it.call_handle(fun, args, 1)

        thetas = []
        summaries = []
        d_theta = d_sum = None
        for _ in range(n_sim):
            theta_v = mat(call(prior_fun, []), "خروجی priorFun")
            if min(theta_v.shape) != 1:
                raise EvalError("abc: priorFun بردار theta برمی‌گرداند")
            theta = theta_v.ravel()
            sum_v = mat(call(sim_fun, [theta.reshape(-1, 1).copy()]),
                        "خروجی simFun")
            if min(sum_v.shape) != 1:
                raise EvalError(
                    "abc: simFun بردار آماره برمی‌گرداند")
            summary = sum_v.ravel()
            if d_theta is None:
                d_theta, d_sum = len(theta), len(summary)
                if d_sum != len(obs):
                    raise EvalError(
                        "abc: طول آمارهٔ simFun و obsSummary برابر "
                        "نیست")
            elif len(theta) != d_theta or len(summary) != d_sum:
                raise EvalError(
                    "abc: طول خروجی priorFun و simFun ثابت باشد")
            thetas.append(theta)
            summaries.append(summary)
        thetas = np.array(thetas)
        summaries = np.array(summaries)
        # MAD scaling per summary component (robust, data-driven).
        med = np.median(summaries, axis=0)
        mad = np.median(np.abs(summaries - med), axis=0) * 1.4826
        scale = np.where(mad > 0, mad, 1.0)
        dist = np.sqrt(np.sum(((summaries - obs) / scale) ** 2,
                              axis=1))
        n_keep = max(1, int(round(keep_frac * n_sim)))
        order = np.argsort(dist, kind="stable")[:n_keep]
        kept_theta = thetas[order]
        kept_dist = dist[order]

        row = {
            "epsilon": num(kept_dist[-1]),
            "acceptRate": num(n_keep / n_sim),
            "nSim": num(n_sim),
            "nKept": num(n_keep),
            "thetaMean": kept_theta.mean(axis=0).reshape(1, -1),
            "thetaSd": kept_theta.std(axis=0, ddof=1).reshape(1, -1)
            if n_keep > 1 else np.zeros((1, d_theta)),
            "summaryScale": scale.reshape(1, -1),
        }
        info = StructArray(list(row), [[row]])
        return multi_out(it, [kept_theta,
                              kept_dist.reshape(-1, 1), info])

    help_text = (
        "[theta, dist, info] = abc(priorFun, simFun, obsSummary, "
        "nSim [, keepFrac, seed])\n"
        "محاسبات بیزی تقریبی (ABC) بدون درست‌نمایی: theta از پیشین "
        "با priorFun() کشیده و آمارهٔ شبیه‌سازی‌شده با simFun(theta) "
        "ساخته می‌شود و نزدیک‌ترین keepFrac از nSim شبیه‌سازی به "
        "obsSummary نگه داشته می‌شود؛ فاصله پس از مقیاس‌کردن هر "
        "مؤلفه با MAD شبیه‌سازی‌ها اقلیدسی است. theta نمونه‌های "
        "پسین تقریبی و info تلرانس epsilon و نرخ پذیرش است. "
        "تصادف درون priorFun و simFun با rng خودتان بذر می‌گیرد.\n"
        "مثال: rng(7); [th, dist, info] = abc(@() 5*rand, "
        "@(t) t + 0.1*randn, 2.5, 4000, 0.01)")
    return {"abc": (abc, help_text, (-1, 3), "آمار و احتمال")}
