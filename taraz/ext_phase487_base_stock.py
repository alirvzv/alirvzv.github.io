"""Phase 487: base-stock policy under compound-Poisson demand.

Orders arrive as a Poisson process of rate lam per period; each order
has size k with probability sizePmf(k), k = 1..K.  Lead-time demand
is compound Poisson with mean lam*L*E[size]; its exact pmf comes from
the Panjer recursion for compound Poisson,

    g(0) = exp(-lam*L),  g(n) = (lam*L/n) * sum_k k f(k) g(n-k),

truncated once the missing tail mass falls below 1e-13.  The optimal
integer base stock S is the smallest level whose lead-demand CDF
reaches the critical fractile p/(p+h), and expected on-hand/shortage
are exact sums over that pmf (no Normal approximation).
"""


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]

    def base_stock(it, a):
        if len(a) != 5:
            raise EvalError(
                "base_stock پنج ورودی می‌خواهد: [S, cost, info] = "
                "base_stock(lam, sizePmf, lead, h, p)")
        try:
            lam = float(H["scalar"](a[0]))
            lead = float(H["scalar"](a[2]))
            h = float(H["scalar"](a[3]))
            p = float(H["scalar"](a[4]))
        except EvalError:
            raise EvalError(
                "base_stock: lam و lead و h و p باید اسکالر باشند") from None
        try:
            f = H["as_array"](a[1])
        except EvalError:
            raise EvalError("base_stock: sizePmf باید بردار عددی باشد")
        if isinstance(f, str) or f.dtype == object:
            raise EvalError("base_stock: sizePmf باید بردار عددی باشد")
        f = np.asarray(f, dtype=float)
        if f.ndim != 2 or f.size == 0 or min(f.shape) != 1:
            raise EvalError("base_stock: sizePmf بردار ناتهی می‌خواهد")
        f = f.ravel()
        if not np.all(np.isfinite(f)) or np.any(f < 0):
            raise EvalError("base_stock: احتمال‌های sizePmf نامنفی‌اند")
        if abs(f.sum() - 1.0) > 1e-9:
            raise EvalError("base_stock: مجموع sizePmf باید یک باشد")
        if not np.isfinite(lam) or lam < 0:
            raise EvalError("base_stock: lam نرخ ورود سفارش و نامنفی است")
        if not np.isfinite(lead) or lead < 0:
            raise EvalError("base_stock: lead زمان تأمین و نامنفی است")
        if not np.isfinite(h) or h < 0 or not np.isfinite(p) or p <= 0:
            raise EvalError(
                "base_stock: h نامنفی و p هزینهٔ کمبود و مثبت است")
        if h == 0 and lam * lead > 0:
            raise EvalError(
                "base_stock: با h=0 سطح پایهٔ بهینه بی‌نهایت است")

        sizes = np.arange(1, f.size + 1, dtype=float)
        mean_size = float(sizes @ f)
        var_size = float((sizes ** 2) @ f - mean_size ** 2)
        rate = lam * lead
        mean = rate * mean_size
        var = rate * (var_size + mean_size ** 2)
        # Panjer recursion, truncated at tail mass 1e-13 (hard cap so a
        # pathological input cannot loop forever).
        cap = int(mean + 40.0 * (var ** 0.5 + 1.0) + 100)
        cap = min(cap, 200000)
        g = np.zeros(cap + 1)
        g[0] = np.exp(-rate)
        kf = sizes * f
        total = g[0]
        n_max = 0
        for n in range(1, cap + 1):
            k = min(n, f.size)
            g[n] = rate / n * float(kf[:k] @ g[n - k:n][::-1])
            total += g[n]
            n_max = n
            if n > mean and total > 1.0 - 1e-13:
                break
        g = g[:n_max + 1]
        g = g / g.sum()
        cdf = np.cumsum(g)
        cf = p / (p + h) if h > 0 else 1.0
        S = int(np.searchsorted(cdf, cf))
        S = min(S, n_max)
        d = np.arange(n_max + 1, dtype=float)
        on_hand = float(np.maximum(S - d, 0) @ g)
        shortage = float(np.maximum(d - S, 0) @ g)
        cost = h * on_hand + p * shortage
        fill = 1.0 - shortage / mean if mean > 0 else 1.0
        info = H["StructArray"](
            ["meanLeadDemand", "varLeadDemand", "sdLeadDemand",
             "criticalFractile", "cycleService", "fillRate",
             "expOnHand", "expShortage", "leadPmf"],
            [[{"meanLeadDemand": np.array([[mean]]),
               "varLeadDemand": np.array([[var]]),
               "sdLeadDemand": np.array([[var ** 0.5]]),
               "criticalFractile": np.array([[cf]]),
               "cycleService": np.array([[float(cdf[S])]]),
               "fillRate": np.array([[min(1.0, max(0.0, fill))]]),
               "expOnHand": np.array([[on_hand]]),
               "expShortage": np.array([[shortage]]),
               "leadPmf": g.reshape(1, -1)}]])
        return H["multi_out"](it, [np.array([[float(S)]]),
                                   np.array([[cost]]), info])

    help_text = (
        "[S, cost, info] = base_stock(lam, sizePmf, lead, h, p)\n"
        "سیاست موجودی پایه با تقاضای مرکب: سفارش‌ها با نرخ پواسون lam "
        "در هر دوره می‌رسند و اندازهٔ هر سفارش k با احتمال sizePmf(k) "
        "است (k از 1). توزیع دقیق تقاضای زمان تأمین با بازگشت پانجر "
        "ساخته می‌شود، نه تقریب نرمال؛ S کوچک‌ترین سطح صحیحی است که "
        "تابع توزیع تجمعی تقاضای تأمین در آن به کسر بحرانی p/(p+h) "
        "برسد، که h هزینهٔ نگهداری و p هزینهٔ کمبود هر واحد در دوره "
        "است. info میانگین و واریانس تقاضای تأمین، سطح خدمت چرخه، نرخ "
        "پرشدن، موجودی و کمبود مورد انتظار و خود توزیع تقاضای تأمین "
        "(leadPmf از صفر) را دارد. خروجی تکی همان S است.\n"
        "مثال: [S, cost, info] = base_stock(2, [0.7 0.3], 3, 1, 19)")
    return {"base_stock": (base_stock, help_text, (5, 3),
                           "جعبه‌ابزار مهندسی صنایع")}
