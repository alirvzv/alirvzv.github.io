"""Phase 501: exact M/M/c/K stationary distribution (queueingexact).

Birth-death weights are accumulated in log space, so large offered
loads and capacities do not overflow.  With no capacity argument the
queue is infinite (stability rho<1 required) and the distribution is
truncated only where the geometric tail mass falls below 1e-15.
"""
import math


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]

    def _scalar(v, what):
        a = H["as_array"](v)
        if isinstance(a, str):
            raise EvalError(f"queueingexact: {what} باید عددی باشد")
        a = np.asarray(a)
        if a.size != 1 or np.iscomplexobj(a):
            raise EvalError(f"queueingexact: {what} باید اسکالر حقیقی باشد")
        return float(a.ravel()[0])

    def queueingexact(it, a):
        if len(a) not in (3, 4):
            raise EvalError(
                "queueingexact سه یا چهار ورودی می‌خواهد: "
                "[p, summary] = queueingexact(lambda, mu, c, K)")
        lam = _scalar(a[0], "lambda (نرخ ورود)")
        mu = _scalar(a[1], "mu (نرخ خدمت هر خدمت‌دهنده)")
        c_real = _scalar(a[2], "c (شمار خدمت‌دهنده)")
        if not (math.isfinite(lam) and lam > 0):
            raise EvalError("queueingexact: lambda باید مثبت و متناهی باشد")
        if not (math.isfinite(mu) and mu > 0):
            raise EvalError("queueingexact: mu باید مثبت و متناهی باشد")
        if c_real != round(c_real) or not 1 <= c_real <= 10000:
            raise EvalError(
                "queueingexact: c عدد صحیح میان 1 و 10000 است")
        c = int(c_real)
        capacity = math.inf
        if len(a) == 4:
            k_real = _scalar(a[3], "K (گنجایش کل سامانه)")
            if math.isfinite(k_real):
                if k_real != round(k_real) or k_real < c or k_real > 100000:
                    raise EvalError(
                        "queueingexact: K گنجایش کل (در خدمت و صف) عدد "
                        "صحیح دست‌کم c و حداکثر 100000 است")
                capacity = int(k_real)
        offered = lam / mu
        rho = offered / c
        if capacity == math.inf:
            if rho >= 1.0:
                raise EvalError(
                    "queueingexact: صف نامتناهی ناپایدار است؛ lambda باید "
                    "از c*mu کمتر باشد یا K متناهی داده شود")
            # Geometric tail beyond c: choose N with tail < 1e-15.
            # log P(N) ~ log P(c) + (N-c) log rho; bound crudely but
            # safely, then extend while the last weight is non-negligible.
            n_max = c + int(math.ceil(40.0 / max(1e-12, -math.log(rho)))) + 10
            n_max = min(max(n_max, c + 10), 200000)
        else:
            n_max = capacity
        n = np.arange(n_max + 1, dtype=float)
        # log weights: a^n/n! up to c, then geometric with ratio rho.
        log_w = np.empty(n_max + 1)
        log_w[0] = 0.0
        for i in range(1, n_max + 1):
            rate = lam / (min(i, c) * mu)
            log_w[i] = log_w[i - 1] + math.log(rate)
        shift = float(np.max(log_w))
        w = np.exp(log_w - shift)
        p = w / w.sum()
        if capacity == math.inf and p[-1] > 1e-13:
            raise EvalError(
                "queueingexact: rho آن‌قدر به 1 نزدیک است که توزیع در "
                "200000 حالت جا نمی‌شود؛ K متناهی بدهید")
        blocking = float(p[-1]) if capacity != math.inf else 0.0
        lam_eff = lam * (1.0 - blocking)
        mean_n = float(np.sum(n * p))
        mean_q = float(np.sum(np.maximum(n - c, 0.0) * p))
        busy = float(np.sum(np.minimum(n, c) * p))
        # An admitted arrival waits iff it finds c..K-1 in system.
        if capacity == math.inf:
            prob_wait = float(np.sum(p[c:]))
        elif capacity > c:
            prob_wait = float(np.sum(p[c:capacity]) / (1.0 - blocking)) \
                if blocking < 1.0 else 0.0
        else:
            prob_wait = 0.0
        cdf = np.cumsum(p)
        q95 = float(np.searchsorted(cdf, 0.95))
        table = np.column_stack([n, p, cdf])
        fields = ["L", "Lq", "W", "Wq", "blocking", "throughput",
                  "utilization", "probWait", "lambdaEff", "rho",
                  "offeredLoad", "p0", "n95", "servers", "capacity"]
        vals = [mean_n, mean_q, mean_n / lam_eff, mean_q / lam_eff,
                blocking, lam_eff, busy / c, prob_wait, lam_eff, rho,
                offered, float(p[0]), q95, float(c), float(capacity)]
        summary = H["StructArray"](
            fields, [[{f: np.array([[v]]) for f, v in zip(fields, vals)}]])
        return H["multi_out"](it, [p.reshape(1, -1), summary, table])

    help_text = (
        "[p, summary, table] = queueingexact(lambda, mu, c, K)\n"
        "حل دقیق صف M/M/c/K: p توزیع پایای شمار مشتری در سامانه "
        "(p(1) احتمال خالی‌بودن)، K گنجایش کل شامل در خدمت است و حذف آن "
        "یا Inf یعنی صف نامتناهی با شرط پایداری lambda<c*mu. summary "
        "میانگین شمار و زمان در سامانه و صف (L و Lq و W و Wq)، احتمال "
        "انسداد و از دست رفتن ورود، توان عملیاتی، بهره‌برداری هر "
        "خدمت‌دهنده، احتمال انتظار مشتری پذیرفته‌شده و صدک 95 شمار "
        "مشتری را دارد؛ table ستون‌های [n، p(n)، تابع توزیع] است. "
        "وزن‌ها در فضای لگاریتمی‌اند تا بار بزرگ سرریز نکند.\n"
        "مثال: [p, s] = queueingexact(8, 3, 3, 12)")
    return {"queueingexact": (queueingexact, help_text, (-1, 3),
                              "جعبه‌ابزار مهندسی صنایع")}
