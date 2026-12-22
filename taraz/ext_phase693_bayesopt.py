"""Phase 693: bayesopt -- Gaussian-process Bayesian optimization.

[x, fval, info] = bayesopt(fun, lb, ub, 'MaxEval', n, ...
    'InitPoints', m, 'Acquisition', 'ei'|'ucb'|'pi', 'Seed', k)
Minimises fun (called with a column vector) over the box [lb, ub]
with a GP surrogate: RBF kernel on the unit cube, output
standardised, length-scale / signal / noise chosen each round by
maximising the log marginal likelihood over a grid.  The acquisition
(expected improvement by default, or GP-UCB / probability of
improvement) is maximised over a large Halton candidate pool plus
local perturbations of the incumbent.  info holds every evaluated
point and value, the best-so-far curve and the fitted length-scale.
Deterministic for a fixed Seed.
"""
import math


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]
    multi_out = H["multi_out"]
    StructArray = H["StructArray"]

    def num(x):
        return np.array([[float(x)]])

    def bayesopt(it, a):
        if len(a) < 3:
            raise EvalError("bayesopt سه ورودی می‌خواهد: "
                            "[x, f] = bayesopt(@(x) (x(1)-2)^2, 0, 5)")
        fun = a[0]
        lb = np.asarray(H["as_array"](a[1]), dtype=float).ravel()
        ub = np.asarray(H["as_array"](a[2]), dtype=float).ravel()
        if lb.size == 0 or lb.shape != ub.shape \
                or not np.all(np.isfinite(lb)) \
                or not np.all(np.isfinite(ub)) or np.any(ub <= lb):
            raise EvalError("bayesopt: lb و ub بردارهای هم‌اندازه با "
                            "ub بزرگ‌تر از lb اند")
        d = lb.size
        if d > 20:
            raise EvalError("bayesopt: بیش از 20 بعد پشتیبانی نمی‌شود")
        opts = H["name_value"]("bayesopt", a[3:], [
            "MaxEval", "InitPoints", "Acquisition", "Seed", "Kappa"])
        max_eval = int(float(H["scalar"](opts["MaxEval"]))) \
            if "MaxEval" in opts else 40
        init_pts = int(float(H["scalar"](opts["InitPoints"]))) \
            if "InitPoints" in opts else max(3, 2 * d)
        acq = H["text_of"](opts["Acquisition"]).lower() \
            if "Acquisition" in opts else "ei"
        if acq not in ("ei", "ucb", "pi"):
            raise EvalError("bayesopt: Acquisition یکی از ei و ucb "
                            "و pi است")
        kappa = float(H["scalar"](opts["Kappa"])) \
            if "Kappa" in opts else 2.0
        seed = int(float(H["scalar"](opts["Seed"]))) \
            if "Seed" in opts else 0
        if not 1 <= max_eval <= 1000 or not 1 <= init_pts <= max_eval \
                or kappa < 0 or seed < 0:
            raise EvalError("bayesopt: گزینه‌ای بیرون دامنه است")

        rng = np.random.default_rng(seed)
        span = ub - lb

        def evaluate(u):
            x = lb + u * span
            if isinstance(fun, str):
                out = it.call_named(fun, [x.reshape(-1, 1)], 1)
            else:
                out = it.call_handle(fun, [x.reshape(-1, 1)], 1)
            v = float(H["scalar"](out))
            if not math.isfinite(v):
                raise EvalError("bayesopt: تابع مقدار نامتناهی داد")
            return v

        def halton(count, dim, skip):
            primes = [2, 3, 5, 7, 11, 13, 17, 19, 23, 29,
                      31, 37, 41, 43, 47, 53, 59, 61, 67, 71]
            pts = np.zeros((count, dim))
            for j in range(dim):
                base = primes[j]
                for i in range(count):
                    idx, f, val = i + 1 + skip, 1.0, 0.0
                    while idx > 0:
                        f /= base
                        val += f * (idx % base)
                        idx //= base
                    pts[i, j] = val
            return pts

        U = [halton(init_pts, d, 10 * seed)[i] for i in range(init_pts)]
        Y = [evaluate(u) for u in U]
        length_scale = 0.3

        def fit_gp(Uarr, ystd):
            best = None
            sq = ((Uarr[:, None, :] - Uarr[None, :, :]) ** 2).sum(2)
            for ls in (0.05, 0.1, 0.2, 0.35, 0.6, 1.0):
                K0 = np.exp(-0.5 * sq / ls ** 2)
                for noise in (1e-8, 1e-6, 1e-4, 1e-2):
                    K = K0 + noise * np.eye(len(Uarr))
                    try:
                        L = np.linalg.cholesky(K)
                    except np.linalg.LinAlgError:
                        continue
                    alpha_v = np.linalg.solve(
                        L.T, np.linalg.solve(L, ystd))
                    ll = -0.5 * ystd @ alpha_v \
                        - np.log(np.diag(L)).sum() \
                        - 0.5 * len(Uarr) * math.log(2 * math.pi)
                    if best is None or ll > best[0]:
                        best = (ll, ls, noise, L, alpha_v)
            return best

        while len(Y) < max_eval:
            Uarr = np.array(U)
            yarr = np.array(Y)
            mu_y, sd_y = yarr.mean(), yarr.std() or 1.0
            ystd = (yarr - mu_y) / sd_y
            _, length_scale, noise, L, alpha_v = fit_gp(Uarr, ystd)
            pool = halton(4000, d, 1000 + 37 * len(Y))
            incumbent = Uarr[np.argmin(yarr)]
            local = np.clip(incumbent + rng.normal(
                0, 0.05, (1000, d)), 0, 1)
            cand = np.vstack([pool, local])
            sq = ((cand[:, None, :] - Uarr[None, :, :]) ** 2).sum(2)
            Ks = np.exp(-0.5 * sq / length_scale ** 2)
            mean = Ks @ alpha_v
            V = np.linalg.solve(L, Ks.T)
            var = np.maximum(1.0 + noise - (V ** 2).sum(0), 0.0)
            sd = np.sqrt(var)
            best_std = ystd.min()
            if acq == "ucb":
                score = -(mean - kappa * sd)  # minimise: LCB
            else:
                imp = best_std - mean
                z = np.where(sd > 1e-12, imp / np.maximum(sd, 1e-12),
                             0.0)
                cdf = 0.5 * (1 + np.vectorize(math.erf)(z / math.sqrt(2)))
                if acq == "pi":
                    score = cdf
                else:
                    pdf = np.exp(-0.5 * z ** 2) / math.sqrt(2 * math.pi)
                    score = np.where(sd > 1e-12, imp * cdf + sd * pdf,
                                     np.maximum(imp, 0.0))
            nxt = cand[int(np.argmax(score))]
            U.append(nxt)
            Y.append(evaluate(nxt))

        Uarr = np.array(U)
        yarr = np.array(Y)
        best_i = int(np.argmin(yarr))
        x_best = lb + Uarr[best_i] * span
        fields = ["X", "y", "bestCurve", "evaluations",
                  "lengthScale", "acquisition", "seed"]
        row = {"X": lb + Uarr * span, "y": yarr.reshape(-1, 1),
               "bestCurve": np.minimum.accumulate(yarr).reshape(1, -1),
               "evaluations": num(len(Y)),
               "lengthScale": num(length_scale),
               "acquisition": acq, "seed": num(seed)}
        info = StructArray(fields, [[row]])
        return multi_out(it, [x_best.reshape(-1, 1),
                              num(yarr[best_i]), info])

    return {"bayesopt": (
        bayesopt,
        "[x, fval, info] = bayesopt(fun, lb, ub, 'MaxEval', 40)\n"
        "بهینه‌سازی بیزی با جانشین فرایند گاوسی روی جعبهٔ [lb, ub]: "
        "هستهٔ RBF روی مکعب واحد، خروجی استانداردشده و ابرپارامترها با "
        "بیشینهٔ درست‌نمایی حاشیه‌ای روی شبکه برگزیده می‌شوند؛ تابع "
        "اکتساب (بهبود موردانتظار، یا GP-UCB و احتمال بهبود) روی "
        "استخر هالتون و همسایگی بهترین نقطه بیشینه می‌شود. info همهٔ "
        "نقاط ارزیابی‌شده و منحنی بهترین مقدار را دارد. بذر ثابت، "
        "نتیجهٔ قطعی می‌دهد.\n"
        "مثال: [x, f] = bayesopt(@(x) (x(1)-2)^2 + 1, 0, 5, "
        "'MaxEval', 30, 'Seed', 1)",
        (-1, 3), "یادگیری ماشین")}
