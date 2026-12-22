"""Phase 486: multi-product newsvendor under a budget constraint.

Independent Normal demands, minimise sum_i cu_i E[(D_i-Q_i)+] +
co_i E[(Q_i-D_i)+] subject to sum_i c_i Q_i <= B, Q_i >= 0.
Lagrangian: at multiplier lam >= 0 product i is a plain newsvendor
with adjusted critical fractile (cu_i - lam*c_i)/(cu_i + co_i),
clipped to [0,1]; spend is monotone decreasing in lam, so bisection
finds the lam that exactly spends a binding budget.  (The existing
core ``newsvendor`` is the single-product unconstrained case; this is
the stronger multi-product budget variant, hence the new name.)
"""
import math


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]

    def vec(name, v):
        try:
            a = H["as_array"](v)
        except EvalError:
            raise EvalError(f"mpnewsvendor: {name} باید بردار عددی باشد")
        if isinstance(a, str) or a.dtype == object:
            raise EvalError(f"mpnewsvendor: {name} باید بردار عددی باشد")
        a = np.asarray(a, dtype=float)
        if a.ndim != 2 or a.size == 0 or min(a.shape) != 1:
            raise EvalError(f"mpnewsvendor: {name} بردار ناتهی می‌خواهد")
        if not np.all(np.isfinite(a)):
            raise EvalError(f"mpnewsvendor: {name} مقدار نامتناهی یا NaN دارد")
        return a.ravel()

    def mpnewsvendor(it, a):
        if len(a) != 6:
            raise EvalError(
                "mpnewsvendor شش ورودی می‌خواهد: [Q, cost, info] = "
                "mpnewsvendor(mu, sigma, cu, co, c, budget)")
        from scipy.stats import norm
        mu = vec("mu", a[0]); sigma = vec("sigma", a[1])
        cu = vec("cu", a[2]); co = vec("co", a[3]); c = vec("c", a[4])
        try:
            budget = float(H["scalar"](a[5]))
        except EvalError:
            raise EvalError("mpnewsvendor: budget باید عدد اسکالر باشد") from None
        n = mu.size
        if not (sigma.size == cu.size == co.size == c.size == n):
            raise EvalError(
                "mpnewsvendor: mu و sigma و cu و co و c باید هم‌طول باشند")
        if np.any(mu < 0) or np.any(sigma < 0):
            raise EvalError("mpnewsvendor: mu و sigma نامنفی‌اند")
        if np.any(cu <= 0) or np.any(co <= 0):
            raise EvalError("mpnewsvendor: cu و co باید مثبت باشند")
        if np.any(c <= 0):
            raise EvalError("mpnewsvendor: هزینهٔ خرید c باید مثبت باشد")
        if not math.isfinite(budget) or budget < 0:
            raise EvalError("mpnewsvendor: budget نامنفی و متناهی است")

        def quantities(lam):
            cf = (cu - lam * c) / (cu + co)
            q = np.zeros(n)
            live = cf > 0
            # sigma = 0: deterministic demand, buy mu while it pays.
            det = live & (sigma == 0)
            q[det] = mu[det]
            rnd = live & (sigma > 0)
            q[rnd] = np.maximum(
                0.0, mu[rnd] + sigma[rnd] * norm.ppf(
                    np.minimum(cf[rnd], 1.0 - 1e-15)))
            return q, cf

        q0, _ = quantities(0.0)
        if float(c @ q0) <= budget:
            lam = 0.0
            q = q0
        else:
            lo, hi = 0.0, float(np.max(cu / c))  # at hi every cf <= 0
            for _ in range(200):
                mid = 0.5 * (lo + hi)
                qm, _ = quantities(mid)
                if float(c @ qm) > budget:
                    lo = mid
                else:
                    hi = mid
            lam = hi
            q, _ = quantities(lam)
            # Deterministic products jump at lam = cu/c; if the budget
            # still binds after bisection the spend may sit below it,
            # which is the true optimum of the discontinuous problem.
        _, cf_adj = quantities(lam)
        z = np.where(sigma > 0, (q - mu) / np.maximum(sigma, 1e-300), 0.0)
        short = np.where(sigma > 0,
                         sigma * (norm.pdf(z) - z * (1 - norm.cdf(z))),
                         np.maximum(mu - q, 0.0))
        left = np.where(sigma > 0,
                        sigma * (norm.pdf(z) + z * norm.cdf(z)),
                        np.maximum(q - mu, 0.0))
        cost = float(cu @ short + co @ left)
        spent = float(c @ q)
        service = np.where(sigma > 0, norm.cdf(z),
                           (q >= mu).astype(float))
        info = H["StructArray"](
            ["lambda", "spent", "budgetSlack", "expShortage",
             "expLeftover", "serviceLevel", "adjFractile"],
            [[{"lambda": np.array([[lam]]),
               "spent": np.array([[spent]]),
               "budgetSlack": np.array([[budget - spent]]),
               "expShortage": short.reshape(1, -1),
               "expLeftover": left.reshape(1, -1),
               "serviceLevel": service.reshape(1, -1),
               "adjFractile": np.clip(cf_adj, 0, 1).reshape(1, -1)}]])
        return H["multi_out"](it, [q.reshape(1, -1),
                                   np.array([[cost]]), info])

    help_text = (
        "[Q, cost, info] = mpnewsvendor(mu, sigma, cu, co, c, budget)\n"
        "روزنامه‌فروش چندمحصولی با قید بودجه: تقاضای هر محصول نرمال و "
        "مستقل با میانگین mu و انحراف sigma، هزینهٔ کمبود cu و مازاد co "
        "و بهای خرید c هر واحد است؛ مجموع هزینهٔ مورد انتظار کمبود و "
        "مازاد با قید c'*Q <= budget کمینه می‌شود. حل با ضریب لاگرانژ "
        "lambda است: کسر بحرانی هر محصول (cu-lambda*c)/(cu+co) می‌شود و "
        "lambda با دوبخشی چنان یافته می‌شود که بودجهٔ الزام‌آور دقیق "
        "خرج شود؛ بودجهٔ فراخ lambda=0 و پاسخ همان روزنامه‌فروش‌های "
        "مستقل است. info ضریب lambda، مبلغ خرج‌شده، ماندهٔ بودجه، کمبود "
        "و مازاد مورد انتظار و سطح خدمت هر محصول را دارد. خروجی تکی "
        "همان Q است.\n"
        "مثال: [Q, cost, info] = mpnewsvendor([100 50], [20 10], "
        "[9 4], [1 1], [2 3], 260)")
    return {"mpnewsvendor": (mpnewsvendor, help_text, (6, 3),
                             "جعبه‌ابزار مهندسی صنایع")}
