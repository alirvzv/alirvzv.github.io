"""Phase 804: economicdispatch -- lambda-iteration dispatch.

Generator rows are [a b c Pmin Pmax] with cost a*P^2 + b*P + c
per hour and P in MW.  Without losses the equal-incremental-cost
lambda is found by bisection on the clamped dispatch curve
(exact for quadratic costs; linear-cost units sit at a bound).
With an optional loss matrix B (loss = P' B P, B in 1/MW) the
penalty-factor fixed point (2aP+b)/(1 - dLoss/dP) = lambda is
iterated with the balance sum(P) = demand + loss.
"""
import math


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]
    multi_out = H["multi_out"]
    StructArray = H["StructArray"]

    def num(x):
        return np.array([[float(x)]])

    def economicdispatch(it, a):
        if not 2 <= len(a) <= 3:
            raise EvalError(
                "economicdispatch دو یا سه ورودی می‌خواهد: "
                "[P, info] = economicdispatch(gen, demand, B)")
        try:
            gen = np.asarray(H["as_array"](a[0]), dtype=float)
            demand = float(H["scalar"](a[1]))
        except (EvalError, TypeError, ValueError):
            raise EvalError("economicdispatch: ورودی‌ها عددی‌اند") \
                from None
        if gen.ndim != 2 or gen.shape[1] != 5 or gen.shape[0] == 0:
            raise EvalError("economicdispatch: gen ماتریس ۵ ستونی "
                            "[a b c Pmin Pmax] است")
        if not np.all(np.isfinite(gen)) \
                or not math.isfinite(demand):
            raise EvalError("economicdispatch: عضو نامتناهی "
                            "پذیرفته نیست")
        n = gen.shape[0]
        if n > 500:
            raise EvalError("economicdispatch: بیش از ۵۰۰ واحد "
                            "پذیرفته نیست")
        qa, qb, qc = gen[:, 0], gen[:, 1], gen[:, 2]
        pmin, pmax = gen[:, 3], gen[:, 4]
        if np.any(qa < 0) or np.any(pmin < 0) \
                or np.any(pmax < pmin):
            raise EvalError("economicdispatch: a و Pmin نامنفی و "
                            "Pmax >= Pmin است")
        if demand < pmin.sum() - 1e-9 \
                or demand > pmax.sum() + 1e-9:
            raise EvalError(
                "economicdispatch: تقاضا بیرون از [مجموع Pmin، "
                "مجموع Pmax] است")
        bmat = None
        if len(a) == 3:
            try:
                bmat = np.asarray(H["as_array"](a[2]), dtype=float)
            except (EvalError, TypeError, ValueError):
                raise EvalError("economicdispatch: B ماتریس "
                                "عددی است") from None
            if bmat.shape != (n, n) \
                    or not np.all(np.isfinite(bmat)):
                raise EvalError(
                    "economicdispatch: B ماتریس مربعی هم‌بعد با "
                    "شمار واحدها و متناهی است (تلفات = P' B P)")
            bmat = 0.5 * (bmat + bmat.T)

        def dispatch_at(lam, penalty):
            # (2aP+b) * penalty = lam  =>  P = (lam/penalty - b)/2a
            eff = lam / penalty
            p = np.where(qa > 0,
                         (eff - qb) / np.maximum(2 * qa, 1e-12),
                         np.where(eff > qb, pmax, pmin))
            return np.clip(p, pmin, pmax)

        def solve_lambda(target, penalty):
            lo, hi = -1e7, 1e7
            for _ in range(200):
                mid = 0.5 * (lo + hi)
                if dispatch_at(mid, penalty).sum() < target:
                    lo = mid
                else:
                    hi = mid
            lam = 0.5 * (lo + hi)
            p = dispatch_at(lam, penalty)
            # Balance repair: linear-cost units make the dispatch
            # curve jump over the target; fill or shed by merit.
            resid = target - p.sum()
            if resid > 1e-12:
                order = np.argsort((2 * qa * p + qb) * penalty)
                for j in order:
                    add = min(resid, pmax[j] - p[j])
                    p[j] += add
                    resid -= add
                    if resid <= 1e-12:
                        break
            elif resid < -1e-12:
                order = np.argsort(-(2 * qa * p + qb) * penalty)
                for j in order:
                    sub = min(-resid, p[j] - pmin[j])
                    p[j] -= sub
                    resid += sub
                    if resid >= -1e-12:
                        break
            return lam, p

        penalty = np.ones(n)
        lam, p = solve_lambda(demand, penalty)
        losses = 0.0
        if bmat is not None:
            for _ in range(100):
                losses = float(p @ bmat @ p)
                if demand + losses > pmax.sum() + 1e-9:
                    raise EvalError(
                        "economicdispatch: تقاضا به‌همراه تلفات "
                        "از ظرفیت کل بیشتر است")
                dloss = 2.0 * (bmat @ p)
                if np.any(dloss >= 1.0):
                    raise EvalError(
                        "economicdispatch: مشتق تلفات به یک رسید؛ "
                        "ماتریس B برای این نقطه معتبر نیست")
                new_penalty = 1.0 / (1.0 - dloss)
                lam, p_new = solve_lambda(demand + losses,
                                          new_penalty)
                step = np.max(np.abs(p_new - p))
                p = 0.5 * p + 0.5 * p_new
                penalty = new_penalty
                if step < 1e-10:
                    break
            losses = float(p @ bmat @ p)
            # Final exact balance correction on the freest unit.
            resid = demand + losses - p.sum()
            free = np.where((p > pmin + 1e-9)
                            & (p < pmax - 1e-9))[0]
            if abs(resid) > 1e-7 and len(free):
                j = free[np.argmax(pmax[free] - pmin[free])]
                p[j] = min(max(p[j] + resid, pmin[j]), pmax[j])
                losses = float(p @ bmat @ p)
        marginal = 2 * qa * p + qb
        row = {
            "lambda": num(lam),
            "totalCost": num(np.sum(qa * p ** 2 + qb * p + qc)),
            "losses": num(losses),
            "marginalCosts": marginal.reshape(1, -1),
            "penaltyFactors": penalty.reshape(1, -1),
            "totalGeneration": num(p.sum()),
        }
        info = StructArray(list(row.keys()), [[row]])
        return multi_out(it, [p.reshape(-1, 1), info])

    return {
        "economicdispatch": (
            economicdispatch,
            "[P, info] = economicdispatch(gen, demand, B)\n"
            "توزیع اقتصادی بار میان واحدهای روشن با هزینهٔ "
            "افزایشی برابر (تکرار لامبدا): سطر gen یعنی "
            "[a b c Pmin Pmax] با هزینهٔ ساعتی aP^2+bP+c و توان "
            "MW و demand تقاضای MW است. واحدهای خطی (a=0) روی "
            "کران می‌نشینند. با ماتریس تلفات اختیاری B (تلفات = "
            "P' B P) ضریب جریمهٔ 1/(1-dLoss/dP) در شرط بهینگی "
            "می‌آید و تراز مجموع تولید = تقاضا + تلفات است. P "
            "توان هر واحد (ستونی) و info لامبدای سامانه، هزینهٔ "
            "کل، تلفات، هزینه‌های حاشیه‌ای و ضریب‌های جریمه را "
            "می‌دهد.\n"
            "مثال: [P, info] = economicdispatch([0.05 10 0 0 "
            "200; 0.1 20 0 0 200], 150)",
            (-1, 2), "انرژی و محیط‌زیست"),
    }
