"""Phase 511: optimal burn-in for a weak/main mixture (burnin).

A fraction pWeak of units is weak (Weibull beta1, eta1), the rest
main (beta2, eta2).  Burn-in for time t costs cBurn per unit time
per unit started plus cRepair per burn-in failure; survivors ship
and a field failure within the mission costs cField.  The expected
cost per shipped unit is minimised over t by a log grid plus local
refinement, so a non-convex mixture cost cannot trap the search.
"""
import math


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]

    def _vec(v, what):
        a = H["as_array"](v)
        if isinstance(a, str):
            raise EvalError(f"burnin: {what} باید عددی باشد")
        a = np.asarray(a)
        if np.iscomplexobj(a) or a.ndim != 2 or min(a.shape) != 1 \
                or a.size == 0:
            raise EvalError(f"burnin: {what} باید بردار ناتهی حقیقی باشد")
        a = np.asarray(a, dtype=float).ravel()
        if not np.all(np.isfinite(a)):
            raise EvalError(f"burnin: {what} نباید NaN یا Inf داشته باشد")
        return a

    def burnin(it, a):
        if len(a) != 5:
            raise EvalError(
                "burnin پنج ورودی می‌خواهد: [tOpt, summary, table] = "
                "burnin(pWeak, beta, eta, costs, mission)")
        p_mat = _vec(a[0], "pWeak (سهم زیرجمعیت ضعیف)")
        beta = _vec(a[1], "beta (شکل وایبول ضعیف و اصلی)")
        eta = _vec(a[2], "eta (مقیاس وایبول ضعیف و اصلی)")
        costs = _vec(a[3], "costs [هزینهٔ زمان سوختگی، خرابی سوختگی، "
                             "خرابی میدان]")
        mission_mat = _vec(a[4], "mission (مدت مأموریت پس از تحویل)")
        if p_mat.size != 1 or not 0.0 <= p_mat[0] <= 1.0:
            raise EvalError("burnin: pWeak احتمال میان 0 و 1 است")
        p_weak = float(p_mat[0])
        if beta.size != eta.size or beta.size not in (1, 2):
            raise EvalError(
                "burnin: beta و eta بردارهای هم‌اندازهٔ یک یا "
                "دوعضوی‌اند (ضعیف، اصلی)")
        if np.any(beta <= 0) or np.any(eta <= 0):
            raise EvalError("burnin: beta و eta باید مثبت باشند")
        if beta.size == 1:
            if p_weak not in (0.0, 1.0):
                raise EvalError(
                    "burnin: با یک مؤلفه pWeak باید 0 یا 1 باشد")
            weights = np.array([1.0])
        else:
            weights = np.array([p_weak, 1.0 - p_weak])
        if costs.size != 3 or np.any(costs < 0):
            raise EvalError(
                "burnin: costs سه هزینهٔ نامنفی است: [زمان سوختگی، "
                "خرابی در سوختگی، خرابی در میدان]")
        if mission_mat.size != 1 or mission_mat[0] <= 0:
            raise EvalError("burnin: mission مدت مثبت مأموریت است")
        mission = float(mission_mat[0])
        c_burn, c_repair, c_field = (float(v) for v in costs)

        def reliability(t):
            t = np.asarray(t, dtype=float)
            surv = np.exp(-(t[..., None] / eta) ** beta)
            return surv @ weights

        def hazard(t):
            if t <= 0:
                # Limit may be 0, finite or infinite by smallest beta.
                b_min = beta[weights > 0].min()
                if b_min < 1:
                    return math.inf
                if b_min > 1:
                    return 0.0
                return float(np.sum(weights[beta == 1] / eta[beta == 1]))
            surv = np.exp(-(t / eta) ** beta)
            dens = surv * (beta / eta) * (t / eta) ** (beta - 1.0)
            return float(weights @ dens / (weights @ surv))

        def cost(t):
            r_t = float(reliability(t))
            if r_t <= 1e-300:
                return math.inf
            r_mission = float(reliability(t + mission)) / r_t
            return (c_burn * t + c_repair * (1.0 - r_t)) / r_t \
                + c_field * (1.0 - r_mission)

        eta_ref = float(np.max(eta[weights > 0]))
        grid = np.concatenate(
            ([0.0], np.geomspace(eta_ref * 1e-5, eta_ref * 3.0, 600)))
        costs_grid = np.array([cost(t) for t in grid])
        k = int(np.argmin(costs_grid))
        t_opt, cost_opt = float(grid[k]), float(costs_grid[k])
        if 0 < k < grid.size - 1:
            from scipy.optimize import minimize_scalar
            res = minimize_scalar(cost, bounds=(grid[k - 1], grid[k + 1]),
                                  method="bounded",
                                  options={"xatol": eta_ref * 1e-12})
            if res.fun < cost_opt:
                t_opt, cost_opt = float(res.x), float(res.fun)
        cost_zero = cost(0.0)
        if cost_zero <= cost_opt:
            t_opt, cost_opt = 0.0, cost_zero
        r_opt = float(reliability(t_opt))
        rel_mission_opt = float(reliability(t_opt + mission)) / r_opt
        rel_mission_zero = float(reliability(mission))
        curve_t = np.concatenate(
            ([0.0], np.geomspace(eta_ref * 1e-4, eta_ref, 49)))
        table = np.column_stack([
            curve_t,
            [cost(t) for t in curve_t],
            [float(reliability(t + mission)) / float(reliability(t))
             for t in curve_t],
            [hazard(t) for t in curve_t],
        ])
        fields = ["tOpt", "costOpt", "costNoBurnin", "saving",
                  "reliabilityMissionOpt", "reliabilityMissionNoBurnin",
                  "yield", "hazardOpt"]
        vals = [t_opt, cost_opt, cost_zero, cost_zero - cost_opt,
                rel_mission_opt, rel_mission_zero, r_opt, hazard(t_opt)]
        summary = H["StructArray"](
            fields, [[{f: np.array([[v]]) for f, v in zip(fields, vals)}]])
        return H["multi_out"](it, [np.array([[t_opt]]), summary, table])

    help_text = (
        "[tOpt, summary, table] = burnin(pWeak, beta, eta, costs, "
        "mission)\n"
        "سوختگی آغازین بهینه برای آمیختهٔ ضعیف و اصلی: سهم pWeak از "
        "واحدها وایبول (beta(1),eta(1)) و بقیه (beta(2),eta(2)) "
        "دارند. costs برابر [هزینهٔ واحد زمان سوختگی، هزینهٔ خرابی "
        "در سوختگی، هزینهٔ خرابی در میدان] و mission مدت مأموریت پس "
        "از تحویل است؛ هزینهٔ مورد انتظار هر واحد تحویلی روی زمان "
        "سوختگی با شبکهٔ لگاریتمی و پالایش محلی کمینه می‌شود تا "
        "هزینهٔ نامحدب آمیخته جست‌وجو را گیر نیندازد. summary زمان و "
        "هزینهٔ بهینه، هزینهٔ بی‌سوختگی و صرفه‌جویی، قابلیت اطمینان "
        "مأموریت با و بی سوختگی، بازده تحویل و نرخ خرابی در tOpt را "
        "دارد؛ table منحنی [t، هزینه، قابلیت اطمینان مأموریت، نرخ "
        "خرابی] است.\n"
        "مثال: [t, s] = burnin(0.1, [0.5 2], [50 5000], [0.01 10 1000], 1000)")
    return {"burnin": (burnin, help_text, (-1, 3),
                       "جعبه‌ابزار مهندسی صنایع")}
