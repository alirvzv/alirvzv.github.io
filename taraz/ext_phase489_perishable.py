"""Phase 489: perishable inventory, fixed lifetime, FIFO issuing.

Each period stock is ordered up to base level S (zero lead time),
demand D with given pmf over 0..K is met oldest-first (FIFO), units
reaching age shelfLife expire and are wasted.  Per-period cost is
h*E[on hand after demand] + p*E[shortage] + w*E[expired].  The cost
of every candidate S is evaluated on one common seeded demand stream
(common random numbers, so comparisons are not sampling noise), all
candidates simulated side by side as age-cohort rows; S* is the
cheapest.  A degenerate pmf makes the simulation exact.
"""


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]

    def perishable(it, a):
        if len(a) != 5:
            raise EvalError(
                "perishable پنج ورودی می‌خواهد: [S, cost, info] = "
                "perishable(demandPmf, shelfLife, h, p, w)")
        try:
            f = H["as_array"](a[0])
        except EvalError:
            raise EvalError("perishable: demandPmf باید بردار عددی باشد")
        if isinstance(f, str) or f.dtype == object:
            raise EvalError("perishable: demandPmf باید بردار عددی باشد")
        f = np.asarray(f, dtype=float)
        if f.ndim != 2 or f.size == 0 or min(f.shape) != 1:
            raise EvalError("perishable: demandPmf بردار ناتهی می‌خواهد")
        f = f.ravel()
        if not np.all(np.isfinite(f)) or np.any(f < 0):
            raise EvalError("perishable: احتمال‌های demandPmf نامنفی‌اند")
        if abs(f.sum() - 1.0) > 1e-9:
            raise EvalError("perishable: مجموع demandPmf باید یک باشد")
        try:
            shelf = float(H["scalar"](a[1]))
            h = float(H["scalar"](a[2]))
            p = float(H["scalar"](a[3]))
            w = float(H["scalar"](a[4]))
        except EvalError:
            raise EvalError(
                "perishable: shelfLife و h و p و w باید اسکالر باشند") from None
        if shelf != int(shelf) or not 1 <= shelf <= 60:
            raise EvalError(
                "perishable: shelfLife عمر مفید صحیح میان 1 و 60 دوره است")
        shelf = int(shelf)
        if not (np.isfinite(h) and np.isfinite(p) and np.isfinite(w)):
            raise EvalError("perishable: هزینه‌ها باید متناهی باشند")
        if h < 0 or w < 0 or p <= 0:
            raise EvalError(
                "perishable: h و w نامنفی و p هزینهٔ کمبود و مثبت است")

        values = np.arange(f.size, dtype=float)
        mean = float(values @ f)
        var = float((values ** 2) @ f - mean ** 2)
        s_hi = int(np.ceil(mean + 6.0 * var ** 0.5)) + 1
        s_hi = max(s_hi, int(values[f > 0].max()) if np.any(f > 0) else 0)
        s_hi = min(s_hi, 400)
        cands = np.arange(0, s_hi + 1)
        periods = 40000
        warm = 2000
        rng = np.random.default_rng(20261222)
        demands = rng.choice(f.size, size=periods, p=f).astype(float)
        # cohorts[:, j] = units with j periods of life already used;
        # column shelf-1 expires at the end of this period.
        cohorts = np.zeros((cands.size, shelf))
        tot_hold = np.zeros(cands.size)
        tot_short = np.zeros(cands.size)
        tot_waste = np.zeros(cands.size)
        counted = 0
        for t in range(periods):
            on_hand = cohorts.sum(axis=1)
            cohorts[:, 0] += np.maximum(cands - on_hand, 0.0)
            d = demands[t]
            # FIFO: consume oldest cohort first.
            remaining = np.full(cands.size, d)
            for j in range(shelf - 1, -1, -1):
                take = np.minimum(cohorts[:, j], remaining)
                cohorts[:, j] -= take
                remaining -= take
            expired = cohorts[:, shelf - 1].copy()
            if t >= warm:
                counted += 1
                tot_hold += cohorts.sum(axis=1)
                tot_short += remaining
                tot_waste += expired
            # Age everything one period; expired units leave.
            cohorts[:, 1:] = cohorts[:, :-1]
            cohorts[:, 0] = 0.0
        exp_hold = tot_hold / counted
        exp_short = tot_short / counted
        exp_waste = tot_waste / counted
        costs = h * exp_hold + p * exp_short + w * exp_waste
        best = int(np.argmin(costs))
        S = int(cands[best])
        fill = 1.0 - exp_short[best] / mean if mean > 0 else 1.0
        info = H["StructArray"](
            ["expOnHand", "expShortage", "expWaste", "fillRate",
             "meanDemand", "costByS", "candidates", "periods"],
            [[{"expOnHand": np.array([[float(exp_hold[best])]]),
               "expShortage": np.array([[float(exp_short[best])]]),
               "expWaste": np.array([[float(exp_waste[best])]]),
               "fillRate": np.array([[min(1.0, max(0.0, fill))]]),
               "meanDemand": np.array([[mean]]),
               "costByS": costs.reshape(1, -1),
               "candidates": cands.astype(float).reshape(1, -1),
               "periods": np.array([[float(counted)]])}]])
        return H["multi_out"](it, [np.array([[float(S)]]),
                                   np.array([[float(costs[best])]]), info])

    help_text = (
        "[S, cost, info] = perishable(demandPmf, shelfLife, h, p, w)\n"
        "موجودی فسادپذیر با عمر ثابت و صدور FIFO: هر دوره موجودی تا سطح "
        "پایهٔ S پر می‌شود (زمان تأمین صفر)، تقاضا با توزیع demandPmf "
        "روی 0 تا K از کهنه‌ترین واحدها برآورده می‌شود و واحدی که به سن "
        "shelfLife برسد منقضی و دور ریخته می‌شود. هزینهٔ هر دوره "
        "h*E[موجودی] + p*E[کمبود] + w*E[انقضا] است و هزینهٔ همهٔ Sهای "
        "نامزد روی یک جریان تقاضای بذرثابت مشترک شبیه‌سازی می‌شود تا "
        "مقایسه نوفهٔ نمونه‌گیری نباشد؛ S* ارزان‌ترین است. info موجودی، "
        "کمبود و انقضای مورد انتظار، نرخ پرشدن و منحنی هزینه برحسب S را "
        "دارد. خروجی تکی همان S است.\n"
        "مثال: [S, cost, info] = perishable([0.1 0.2 0.4 0.2 0.1], "
        "2, 1, 20, 5)")
    return {"perishable": (perishable, help_text, (5, 3),
                           "جعبه‌ابزار مهندسی صنایع")}
