"""Phase 802: dcopf -- DC optimal power flow with line limits.

Generators are rows [bus a b c Pmin Pmax] with quadratic cost
a*P^2 + b*P + c (MW), branches [from to x limitMW] with x in per
unit on baseMVA (default 100), and load is the MW demand at each
bus.  The lossless DC model (flow = PTDF * injection) makes the
problem a QP, solved by SLSQP from the unconstrained economic
dispatch.  Locational marginal prices come from the KKT system of
the binding constraints, not from finite differences.
"""
import math


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]
    multi_out = H["multi_out"]
    StructArray = H["StructArray"]

    def num(x):
        return np.array([[float(x)]])

    def matrix(value, name, cols, allow_inf_col=None):
        try:
            arr = np.asarray(H["as_array"](value), dtype=float)
        except (EvalError, TypeError, ValueError):
            raise EvalError(f"{name}: ورودی ماتریس عددی است") \
                from None
        if arr.ndim != 2 or arr.shape[1] != cols or arr.shape[0] == 0:
            raise EvalError(
                f"{name}: ماتریس باید {cols} ستون و دست‌کم یک "
                "سطر داشته باشد")
        check = arr.copy()
        if allow_inf_col is not None:
            check[:, allow_inf_col] = 0.0
        if not np.all(np.isfinite(check)):
            raise EvalError(f"{name}: عضو نامتناهی پذیرفته نیست")
        return arr

    def dcopf(it, a):
        if not 3 <= len(a) <= 4:
            raise EvalError(
                "dcopf سه یا چهار ورودی می‌خواهد: [P, info] = "
                "dcopf(gen, branch, load, baseMVA)")
        gen = matrix(a[0], "dcopf: gen", 6)
        branch = matrix(a[1], "dcopf: branch", 4, allow_inf_col=3)
        try:
            load = np.asarray(H["as_array"](a[2]), dtype=float)
        except (EvalError, TypeError, ValueError):
            raise EvalError("dcopf: load بردار عددی است") from None
        if load.size == 0 or min(load.shape) != 1 \
                or not np.all(np.isfinite(load)):
            raise EvalError("dcopf: load بردار ناتهی بار هر شینه "
                            "(MW) است")
        load = load.ravel()
        nbus = len(load)
        base = 100.0
        if len(a) == 4:
            try:
                base = float(H["scalar"](a[3]))
            except (EvalError, TypeError, ValueError):
                raise EvalError("dcopf: baseMVA اسکالر است") \
                    from None
            if not math.isfinite(base) or base <= 0:
                raise EvalError("dcopf: baseMVA باید مثبت باشد")
        if nbus > 50 or gen.shape[0] > 100 \
                or branch.shape[0] > 200:
            raise EvalError("dcopf: شبکه بیش از ۵۰ شینه پذیرفته "
                            "نیست")
        gbus = gen[:, 0]
        if not np.all(gbus == np.round(gbus)) \
                or gbus.min() < 1 or gbus.max() > nbus:
            raise EvalError("dcopf: شینهٔ هر ژنراتور عدد صحیح "
                            "میان ۱ و شمار شینه‌هاست")
        if np.any(gen[:, 1] < 0) or np.any(gen[:, 4] < 0) \
                or np.any(gen[:, 5] < gen[:, 4]):
            raise EvalError("dcopf: a و Pmin نامنفی‌اند و "
                            "Pmax >= Pmin است")
        ends = branch[:, :2]
        if not np.all(ends == np.round(ends)) \
                or ends.min() < 1 or ends.max() > nbus \
                or np.any(ends[:, 0] == ends[:, 1]):
            raise EvalError("dcopf: شمارهٔ شینه‌های شاخه نادرست "
                            "است")
        if np.any(branch[:, 2] == 0) or np.any(branch[:, 3] <= 0):
            raise EvalError("dcopf: راکتانس شاخه ناصفر و حد شارش "
                            "مثبت است (Inf یعنی بی‌حد)")
        demand = load.sum()
        if demand < gen[:, 4].sum() - 1e-9 \
                or demand > gen[:, 5].sum() + 1e-9:
            raise EvalError(
                "dcopf: بار کل بیرون از [مجموع Pmin، مجموع "
                "Pmax] است و شدنی نیست")
        # Susceptance matrix and PTDF with bus 1 as angle reference.
        bmat = np.zeros((nbus, nbus))
        for f, t, x, _lim in branch:
            f, t = int(f) - 1, int(t) - 1
            bmat[f, f] += 1.0 / x
            bmat[t, t] += 1.0 / x
            bmat[f, t] -= 1.0 / x
            bmat[t, f] -= 1.0 / x
        if nbus > 1:
            try:
                xmat = np.linalg.inv(bmat[1:, 1:])
            except np.linalg.LinAlgError:
                raise EvalError("dcopf: شبکه گسسته است") from None
            xfull = np.zeros((nbus, nbus))
            xfull[1:, 1:] = xmat
        else:
            xfull = np.zeros((1, 1))
        ptdf = np.zeros((branch.shape[0], nbus))
        for i, (f, t, x, _lim) in enumerate(branch):
            f, t = int(f) - 1, int(t) - 1
            ptdf[i] = (xfull[f] - xfull[t]) / x
        # Injection sensitivity to generator outputs: flow =
        # ptdf @ (C P - load), powers in MW cancel the base.
        cmat = np.zeros((nbus, gen.shape[0]))
        for j, b in enumerate(gbus):
            cmat[int(b) - 1, j] = 1.0
        sens = ptdf @ cmat
        flow0 = -ptdf @ load
        limits = branch[:, 3]
        finite = np.isfinite(limits)
        qa, qb, qc = gen[:, 1], gen[:, 2], gen[:, 3]
        pmin, pmax = gen[:, 4], gen[:, 5]

        def cost(p):
            return float(np.sum(qa * p ** 2 + qb * p + qc))

        # Feasible start: unconstrained economic dispatch by
        # lambda bisection (linear-cost units go to a bound).
        def dispatch_at(lam):
            p = np.where(qa > 0, (lam - qb) / np.maximum(2 * qa,
                                                          1e-12),
                         np.where(lam > qb, pmax, pmin))
            return np.clip(p, pmin, pmax)

        lo, hi = -1e7, 1e7
        for _ in range(200):
            mid = 0.5 * (lo + hi)
            if dispatch_at(mid).sum() < demand:
                lo = mid
            else:
                hi = mid
        p0 = dispatch_at(0.5 * (lo + hi))
        # Feasible start from an LP with marginal costs at the
        # midpoint; LP infeasibility is exact infeasibility.
        from scipy.optimize import linprog, minimize
        a_ub, b_ub = [], []
        if np.any(finite):
            a_ub = [sens[finite], -sens[finite]]
            b_ub = [limits[finite] - flow0[finite],
                    limits[finite] + flow0[finite]]
        lp = linprog(qb + qa * (pmin + pmax),
                     A_ub=np.vstack(a_ub) if a_ub else None,
                     b_ub=np.concatenate(b_ub) if b_ub else None,
                     A_eq=np.ones((1, len(pmin))),
                     b_eq=np.array([demand]),
                     bounds=list(zip(pmin, pmax)),
                     method="highs")
        if not lp.success:
            raise EvalError(
                "dcopf: مسئله شدنی نیست؛ حد شارش خط‌ها با بار و "
                "ظرفیت تولید سازگار نیست")
        if cost(lp.x) < cost(p0) or np.any(
                np.abs(sens @ p0 + flow0)[finite]
                > limits[finite] + 1e-9):
            p0 = lp.x
        cons = [{"type": "eq", "fun": lambda p: p.sum() - demand,
                 "jac": lambda p: np.ones_like(p)}]
        if np.any(finite):
            s_fin, f0_fin = sens[finite], flow0[finite]
            lim_fin = limits[finite]
            cons.append({
                "type": "ineq",
                "fun": lambda p: lim_fin - (s_fin @ p + f0_fin),
                "jac": lambda p: -s_fin})
            cons.append({
                "type": "ineq",
                "fun": lambda p: lim_fin + (s_fin @ p + f0_fin),
                "jac": lambda p: s_fin})
        res = minimize(cost, p0,
                       jac=lambda p: 2 * qa * p + qb,
                       bounds=list(zip(pmin, pmax)),
                       constraints=cons, method="SLSQP",
                       options={"ftol": 1e-13, "maxiter": 500})
        p = np.clip(res.x, pmin, pmax)
        flows = sens @ p + flow0
        if not res.success or abs(p.sum() - demand) > 1e-5 \
                or (np.any(finite)
                    and np.max(np.abs(flows[finite])
                               - limits[finite]) > 1e-5):
            raise EvalError(
                "dcopf: مسئله شدنی نیست؛ حد شارش خط‌ها با بار و "
                "ظرفیت تولید سازگار نیست")
        # LMP from KKT: for free generators 2aP+b = lambda -
        # sum_l mu_l * PTDF[l, bus]; LMP_i = lambda - sum mu PTDF.
        binding = np.where(finite
                           & (np.abs(flows) >= limits - 1e-6))[0]
        free = np.where((p > pmin + 1e-7)
                        & (p < pmax - 1e-7))[0]
        lmp = None
        if len(free) >= 1 + len(binding):
            amat = np.ones((len(free), 1 + len(binding)))
            for k, l in enumerate(binding):
                amat[:, 1 + k] = -ptdf[l, gbus[free].astype(int) - 1]
            rhs = 2 * qa[free] * p[free] + qb[free]
            sol, *_ = np.linalg.lstsq(amat, rhs, rcond=None)
            if np.max(np.abs(amat @ sol - rhs)) < 1e-5:
                lmp = sol[0] * np.ones(nbus)
                for k, l in enumerate(binding):
                    lmp -= sol[1 + k] * ptdf[l]
        if lmp is None:
            # Degenerate KKT (every unit at a bound): fall back to
            # a one-sided finite difference of the optimal cost.
            lmp = np.zeros(nbus)
            eps = 0.01
            for i in range(nbus):
                load2 = load.copy()
                load2[i] += eps
                flow02 = -ptdf @ load2
                cons2 = [{"type": "eq",
                          "fun": lambda q: q.sum() - demand - eps,
                          "jac": lambda q: np.ones_like(q)}]
                if np.any(finite):
                    s_fin = sens[finite]
                    lim_fin = limits[finite]
                    f02 = flow02[finite]
                    cons2.append({
                        "type": "ineq",
                        "fun": lambda q: lim_fin - (s_fin @ q + f02),
                        "jac": lambda q: -s_fin})
                    cons2.append({
                        "type": "ineq",
                        "fun": lambda q: lim_fin + (s_fin @ q + f02),
                        "jac": lambda q: s_fin})
                r2 = minimize(cost, p,
                              jac=lambda q: 2 * qa * q + qb,
                              bounds=list(zip(pmin, pmax)),
                              constraints=cons2, method="SLSQP",
                              options={"ftol": 1e-13,
                                       "maxiter": 500})
                lmp[i] = (cost(np.clip(r2.x, pmin, pmax))
                          - cost(p)) / eps
        injection = cmat @ p - load
        theta = xfull @ (injection / base)
        loading = np.where(finite,
                           100.0 * np.abs(flows)
                           / np.where(finite, limits, 1.0), 0.0)
        row = {
            "totalCost": num(cost(p)),
            "anglesDeg": np.rad2deg(theta).reshape(1, -1),
            "lineFlows": flows.reshape(1, -1),
            "lineLoadingPct": loading.reshape(1, -1),
            "bindingLines": (binding + 1).astype(float)
                            .reshape(1, -1),
            "lmp": lmp.reshape(1, -1),
            "totalLoad": num(demand),
        }
        info = StructArray(list(row.keys()), [[row]])
        return multi_out(it, [p.reshape(-1, 1), info])

    return {
        "dcopf": (
            dcopf,
            "[P, info] = dcopf(gen, branch, load, baseMVA)\n"
            "پخش بار بهینهٔ DC بی‌تلفات: کمینه‌سازی هزینهٔ درجهٔ "
            "دوم تولید با تراز توان و حد شارش خط‌ها از راه PTDF. "
            "سطر gen یعنی [شینه a b c Pmin Pmax] با هزینهٔ "
            "aP^2+bP+c و توان MW؛ سطر branch یعنی [از به x حدMW] "
            "با x پریونیت روی baseMVA (پیش‌فرض ۱۰۰) و حد Inf یعنی "
            "بی‌حد؛ load بار MW هر شینه است. P توان بهینهٔ هر "
            "ژنراتور (ستونی) است و info هزینهٔ کل، زاویه‌های "
            "شینه (درجه، شینهٔ ۱ مرجع)، شارش و درصد بارگذاری "
            "خط‌ها، خط‌های مقید و قیمت حاشیه‌ای مکانی lmp هر شینه "
            "از دستگاه KKT قیدهای فعال را می‌دهد. ناشدنی بودن "
            "خطاست.\n"
            "مثال: [P, info] = dcopf([1 0.05 10 0 0 200; "
            "2 0.1 20 0 0 200], [1 2 0.1 60], [0 100])",
            (-1, 2), "انرژی و محیط‌زیست"),
    }
