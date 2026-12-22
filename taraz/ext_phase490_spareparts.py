"""Phase 490: spare-parts stocking by METRIC expected backorders.

Item i fails at rate lam(i) and takes repairTime(i) to repair, so by
Palm's theorem the repair pipeline is Poisson(lam(i)*repairTime(i))
and s spares leave EBO_i(s) = E[(D_i - s)+] expected backorders.
Allocating an integer budget across items to minimise total EBO is a
separable resource-allocation problem solved exactly by dynamic
programming over items x budget (unit costs are integers), not by the
greedy marginal heuristic, which is suboptimal with unequal costs.
"""
import math


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]

    def vec(name, v):
        try:
            a = H["as_array"](v)
        except EvalError:
            raise EvalError(f"spareparts: {name} باید بردار عددی باشد")
        if isinstance(a, str) or a.dtype == object:
            raise EvalError(f"spareparts: {name} باید بردار عددی باشد")
        a = np.asarray(a, dtype=float)
        if a.ndim != 2 or a.size == 0 or min(a.shape) != 1:
            raise EvalError(f"spareparts: {name} بردار ناتهی می‌خواهد")
        if not np.all(np.isfinite(a)):
            raise EvalError(f"spareparts: {name} مقدار نامتناهی یا NaN دارد")
        return a.ravel()

    def spareparts(it, a):
        if len(a) != 4:
            raise EvalError(
                "spareparts چهار ورودی می‌خواهد: [s, ebo, info] = "
                "spareparts(lam, repairTime, unitCost, budget)")
        from scipy.stats import poisson
        lam = vec("lam", a[0])
        rep = vec("repairTime", a[1])
        unit = vec("unitCost", a[2])
        try:
            budget = float(H["scalar"](a[3]))
        except EvalError:
            raise EvalError("spareparts: budget باید اسکالر باشد") from None
        n = lam.size
        if not (rep.size == unit.size == n):
            raise EvalError(
                "spareparts: lam و repairTime و unitCost هم‌طول‌اند")
        if np.any(lam < 0) or np.any(rep < 0):
            raise EvalError("spareparts: lam و repairTime نامنفی‌اند")
        if np.any(unit <= 0) or np.any(unit != np.round(unit)):
            raise EvalError(
                "spareparts: unitCost بهای صحیح مثبت هر قطعه است")
        if budget != int(budget) or not 0 <= budget <= 200000:
            raise EvalError(
                "spareparts: budget صحیح میان 0 و 200000 است")
        budget = int(budget)
        unit = unit.astype(int)
        pipe = lam * rep
        # EBO_i(s) for s = 0..smax_i, smax where the tail is negligible
        # or the budget runs out, whichever comes first.
        ebo_tables = []
        for i in range(n):
            afford = budget // unit[i]
            tail_cap = int(pipe[i] + 12.0 * math.sqrt(pipe[i] + 1.0)) + 2
            smax = int(min(afford, tail_cap))
            s_vals = np.arange(smax + 1)
            # E[(D-s)+] = pipe*(1-F(s-1)) - s*(1-F(s)) for Poisson.
            cdf = poisson.cdf(s_vals, pipe[i])
            cdf_m1 = poisson.cdf(s_vals - 1, pipe[i])
            ebo = pipe[i] * (1 - cdf_m1) - s_vals * (1 - cdf)
            ebo_tables.append(np.maximum(ebo, 0.0))
        # Exact DP: dp[b] = min total EBO spending exactly <= b so far.
        INF = np.inf
        dp = np.full(budget + 1, INF)
        dp[0] = 0.0
        choice = []
        for i in range(n):
            ndp = np.full(budget + 1, INF)
            pick = np.zeros(budget + 1, dtype=int)
            tab = ebo_tables[i]
            for s in range(tab.size):
                spend = s * unit[i]
                cand = np.full(budget + 1, INF)
                cand[spend:] = dp[:budget + 1 - spend] + tab[s]
                better = cand < ndp - 1e-15
                ndp[better] = cand[better]
                pick[better] = s
            dp = ndp
            choice.append(pick)
        best_b = int(np.argmin(dp))
        total_ebo = float(dp[best_b])
        s_opt = np.zeros(n, dtype=int)
        b = best_b
        for i in range(n - 1, -1, -1):
            s_opt[i] = choice[i][b]
            b -= int(s_opt[i]) * int(unit[i])
        spent = int(unit @ s_opt)
        ebo_i = np.array([ebo_tables[i][s_opt[i]] for i in range(n)])
        ready = poisson.cdf(s_opt, pipe)  # P(no backorder) per item
        info = H["StructArray"](
            ["spent", "budgetSlack", "eboPerItem", "readyRate",
             "pipelineMean", "systemReady"],
            [[{"spent": np.array([[float(spent)]]),
               "budgetSlack": np.array([[float(budget - spent)]]),
               "eboPerItem": ebo_i.reshape(1, -1),
               "readyRate": np.asarray(ready, dtype=float).reshape(1, -1),
               "pipelineMean": pipe.reshape(1, -1),
               "systemReady": np.array([[float(np.prod(ready))]])}]])
        return H["multi_out"](it, [s_opt.astype(float).reshape(1, -1),
                                   np.array([[total_ebo]]), info])

    help_text = (
        "[s, ebo, info] = spareparts(lam, repairTime, unitCost, budget)\n"
        "انبارش قطعات یدکی به روش METRIC: قطعهٔ i با نرخ lam خراب "
        "می‌شود و تعمیرش repairTime طول می‌کشد، پس طبق قضیهٔ پالم خط "
        "تعمیر پواسون با میانگین lam*repairTime است و s قطعهٔ یدکی "
        "EBO=E[(D-s)+] پس‌افت مورد انتظار می‌گذارد. تخصیص بودجهٔ صحیح "
        "budget میان قطعات با بهای صحیح unitCost برای کمینه‌کردن مجموع "
        "EBO با برنامه‌ریزی پویای دقیق روی قطعه و بودجه حل می‌شود، نه "
        "حریصانهٔ حاشیه‌ای که با بهاهای نابرابر زیربهینه است. info مبلغ "
        "خرج‌شده، EBO هر قطعه، نرخ آمادگی هر قطعه P(D<=s) و آمادگی کل "
        "سامانه را دارد. خروجی تکی همان s است.\n"
        "مثال: [s, ebo, info] = spareparts([0.5 0.1], [4 10], "
        "[100 500], 2000)")
    return {"spareparts": (spareparts, help_text, (4, 3),
                           "جعبه‌ابزار مهندسی صنایع")}
