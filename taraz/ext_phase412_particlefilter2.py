"""Phase 412: particlefilter2 - bootstrap and auxiliary PF.

Scalar local-level model x(t+1) = x(t) + sigmaState*eps,
y(t) = x(t) + sigmaObs*eta, filtered two ways:

  'bootstrap'  propagate, then weight by the observation density.
  'auxiliary'  (Pitt & Shephard) first resample ancestors using
               the predictive density of y(t) given each particle's
               mean, then propagate and weight by the ratio of the
               true density to the predictive one - much lower
               weight variance when observations are informative.

Both return the filtered mean, the ESS trace and an estimate of
the log marginal likelihood (sum of log mean incremental
weights), which the plain bootstrap filter of phase 247 lacks and
which makes model comparison possible.  Resampling is systematic
and only when ESS drops below N/2 (bootstrap) so weights are
carried properly; the auxiliary filter resamples every step by
construction.
"""
import math


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]
    as_array = H["as_array"]
    text_of = H["text_of"]
    multi_out = H["multi_out"]
    StructArray = H["StructArray"]

    def num(x):
        return np.array([[float(x)]])

    def mat(v, what):
        try:
            a = as_array(v)
        except EvalError:
            raise EvalError(
                f"particlefilter2: {what} ماتریس عددی است") from None
        if not isinstance(a, np.ndarray) or a.ndim != 2 or a.size == 0 \
                or np.iscomplexobj(a):
            raise EvalError(
                f"particlefilter2: {what} ماتریس عددی حقیقی "
                "ناتهی است")
        a = np.asarray(a, dtype=float)
        if not np.all(np.isfinite(a)):
            raise EvalError(f"particlefilter2: {what} باید متناهی باشد")
        return a

    def scal(v, what):
        a = mat(v, what)
        if a.size != 1:
            raise EvalError(f"particlefilter2: {what} اسکالر است")
        return float(a.ravel()[0])

    def particlefilter2(it, a):
        if not 2 <= len(a) <= 7:
            raise EvalError(
                "particlefilter2 دو تا هفت ورودی می‌خواهد: "
                "[xhat, ess, logLik, info] = particlefilter2(y, N "
                "[, seed, sigmaState, sigmaObs, method, x0])")
        yv = mat(a[0], "y")
        if min(yv.shape) != 1:
            raise EvalError("particlefilter2: y بردار مشاهده‌هاست")
        y = yv.ravel()
        n_f = scal(a[1], "N")
        if n_f != int(n_f) or not 10 <= n_f <= 1000000:
            raise EvalError(
                "particlefilter2: N شمار ذره‌هاست (صحیح، دست‌کم 10)")
        n_part = int(n_f)
        seed = scal(a[2], "seed") if len(a) >= 3 else 0.0
        if seed != int(seed) or seed < 0:
            raise EvalError(
                "particlefilter2: seed عدد صحیح نامنفی است")
        sigma_state = scal(a[3], "sigmaState") if len(a) >= 4 else 1.0
        sigma_obs = scal(a[4], "sigmaObs") if len(a) >= 5 else 1.0
        if sigma_state <= 0 or sigma_obs <= 0:
            raise EvalError(
                "particlefilter2: sigmaState و sigmaObs مثبت‌اند")
        method = "bootstrap"
        if len(a) >= 6:
            method = text_of(a[5])
            if method is None or method.strip().lower() not in (
                    "bootstrap", "auxiliary"):
                raise EvalError(
                    "particlefilter2: method یا 'bootstrap' است یا "
                    "'auxiliary'")
            method = method.strip().lower()
        x0 = scal(a[6], "x0") if len(a) >= 7 else 0.0

        rng = np.random.default_rng(int(seed))
        t_len = len(y)
        xhat = np.empty(t_len)
        ess = np.empty(t_len)
        log_lik = 0.0
        log_norm_const = -0.5 * math.log(2 * math.pi * sigma_obs ** 2)
        particles = x0 + sigma_state * rng.standard_normal(n_part)
        weights = np.full(n_part, 1.0 / n_part)
        n_resample = 0

        def systematic_resample(w):
            positions = (rng.random() + np.arange(n_part)) / n_part
            cdf = np.cumsum(w)
            cdf[-1] = 1.0
            return np.searchsorted(cdf, positions)

        for t in range(t_len):
            if method == "auxiliary" and t > 0:
                # Stage 1: ancestor weights from the predictive
                # density N(y_t; x_{t-1}, sigmaState^2+sigmaObs^2).
                var_pred = sigma_state ** 2 + sigma_obs ** 2
                log_g = -0.5 * math.log(2 * math.pi * var_pred) \
                    - 0.5 * (y[t] - particles) ** 2 / var_pred
                log_w1 = np.log(weights) + log_g
                m1 = log_w1.max()
                log_lik += m1 + math.log(
                    float(np.sum(np.exp(log_w1 - m1))))
                w1 = np.exp(log_w1 - m1)
                w1 /= w1.sum()
                idx = systematic_resample(w1)
                n_resample += 1
                ancestors = particles[idx]
                log_g_anc = log_g[idx]
                # Stage 2: propagate and correct the weights.
                particles = ancestors \
                    + sigma_state * rng.standard_normal(n_part)
                log_f = log_norm_const \
                    - 0.5 * ((y[t] - particles) / sigma_obs) ** 2
                log_w2 = log_f - log_g_anc
                m2 = log_w2.max()
                log_lik += m2 + math.log(
                    float(np.mean(np.exp(log_w2 - m2))))
                weights = np.exp(log_w2 - m2)
                weights /= weights.sum()
            else:
                if t > 0:
                    particles = particles \
                        + sigma_state * rng.standard_normal(n_part)
                log_f = log_norm_const \
                    - 0.5 * ((y[t] - particles) / sigma_obs) ** 2
                log_w = np.log(weights) + log_f
                m = log_w.max()
                log_lik += m + math.log(
                    float(np.sum(np.exp(log_w - m))))
                weights = np.exp(log_w - m)
                weights /= weights.sum()
            ess[t] = 1.0 / float(np.sum(weights ** 2))
            xhat[t] = float(weights @ particles)
            if method == "bootstrap" and ess[t] < 0.5 * n_part \
                    and t < t_len - 1:
                idx = systematic_resample(weights)
                particles = particles[idx]
                weights = np.full(n_part, 1.0 / n_part)
                n_resample += 1

        row = {
            "method": method,
            "logLik": num(log_lik),
            "meanEss": num(ess.mean()),
            "minEss": num(ess.min()),
            "nResample": num(n_resample),
            "sigmaState": num(sigma_state),
            "sigmaObs": num(sigma_obs),
        }
        info = StructArray(list(row), [[row]])
        return multi_out(it, [xhat.reshape(1, -1),
                              ess.reshape(1, -1), num(log_lik), info])

    help_text = (
        "[xhat, ess, logLik, info] = particlefilter2(y, N [, seed, "
        "sigmaState, sigmaObs, method, x0])\n"
        "فیلتر ذره‌ای مدل سطح محلی اسکالر به دو روش: 'bootstrap' "
        "(پیش‌روی سپس وزن‌دهی با چگالی مشاهده، بازنمونه‌گیری فقط "
        "وقتی ess از N/2 کمتر شود) و 'auxiliary' (پیت و شفرد: نخست "
        "نیاکان با چگالی پیش‌بینی مشاهده برگزیده می‌شوند، سپس "
        "پیش‌روی و تصحیح وزن؛ واریانس وزن بسیار کمتر وقتی مشاهده "
        "گویاست). logLik برآورد لگاریتم درست‌نمایی حاشیه‌ای است و "
        "مقایسهٔ مدل‌ها را ممکن می‌کند.\n"
        "مثال: [xh, ess, ll, info] = particlefilter2("
        "[1 1.2 0.9 1.1 1.3], 2000, 42, 0.3, 0.5, 'auxiliary')")
    return {"particlefilter2": (particlefilter2, help_text, (-1, 4),
                                "آمار و احتمال")}
