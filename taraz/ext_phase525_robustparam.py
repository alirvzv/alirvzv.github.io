"""Phase 525: robust parameter design, dual response (robustparam).

Given fitted quadratic models for the process mean and for the
log-variance in k coded factors (coefficient order: intercept,
linear, pure quadratic, two-factor interactions), find the operating
point in the box [-bound, bound]^k minimizing the mean squared error
MSE = Var + (mean - target)^2 (Vining-Myers dual response), and
trace the mean/variance Pareto front by sweeping the penalty weight
on (mean - target)^2.  Optimization is multi-start L-BFGS-B from a
deterministic set of starting points, so results are reproducible.
"""
import itertools
import math

import numpy as np
from scipy import optimize as _opt


def _terms(x):
    k = x.size
    vals = [1.0] + list(x) + list(x ** 2)
    vals += [x[i] * x[j] for i, j in itertools.combinations(range(k), 2)]
    return np.array(vals)


def _n_terms(k):
    return 1 + 2 * k + k * (k - 1) // 2


def register(H):
    EvalError = H["EvalError"]
    multi_out = H["multi_out"]
    StructArray = H["StructArray"]

    def num(x):
        return np.array([[float(x)]])

    def coef(v, what):
        a = H["as_array"](v)
        if isinstance(a, str):
            raise EvalError(f"robustparam: {what} بردار عددی است")
        a = np.asarray(a, dtype=float)
        if min(a.shape) != 1 or not np.all(np.isfinite(a)):
            raise EvalError(f"robustparam: {what} بردار متناهی است")
        return a.ravel()

    def robustparam(it, a):
        if len(a) < 3:
            raise EvalError(
                "robustparam سه ورودی می‌خواهد: [x, info] = "
                "robustparam(betaMean, betaLogVar, target)")
        bm = coef(a[0], "betaMean")
        bv = coef(a[1], "betaLogVar")
        if bm.size != bv.size:
            raise EvalError(
                "robustparam: هر دو مدل شمار ضریب برابر دارند")
        k = None
        for cand in range(1, 11):
            if _n_terms(cand) == bm.size:
                k = cand
                break
        if k is None:
            raise EvalError(
                "robustparam: شمار ضریب‌ها با مدل درجه‌دو هیچ kای "
                "نمی‌خواند (1+2k+k(k-1)/2)")
        try:
            target = float(H["scalar"](a[2]))
        except EvalError:
            raise EvalError("robustparam: target اسکالر است") from None
        if not math.isfinite(target):
            raise EvalError("robustparam: target متناهی است")
        opts = H["name_value"]("robustparam", a[3:], ["Bound", "Weights"])
        bound = 1.0
        if "Bound" in opts:
            try:
                bound = float(H["scalar"](opts["Bound"]))
            except EvalError:
                raise EvalError(
                    "robustparam: Bound اسکالر است") from None
            if not (math.isfinite(bound) and bound > 0):
                raise EvalError("robustparam: Bound مثبت است")
        weights = np.array([0.01, 0.1, 0.5, 1.0, 2.0, 10.0, 100.0])
        if "Weights" in opts:
            weights = coef(opts["Weights"], "Weights")
            if np.any(weights <= 0):
                raise EvalError("robustparam: Weights مثبت‌اند")

        def mean_var(x):
            t = _terms(np.asarray(x, dtype=float))
            return float(bm @ t), float(math.exp(bv @ t))

        starts = [np.zeros(k)]
        for j in range(k):
            for s in (-bound, bound):
                pt = np.zeros(k)
                pt[j] = s
                starts.append(pt)
        rng = np.random.default_rng(0)
        starts += [rng.uniform(-bound, bound, k) for _ in range(12)]

        def solve(weight):
            def obj(x):
                mu, var = mean_var(x)
                return var + weight * (mu - target) ** 2
            best = None
            for st in starts:
                res = _opt.minimize(
                    obj, st, method="L-BFGS-B",
                    bounds=[(-bound, bound)] * k)
                if best is None or res.fun < best.fun - 1e-12:
                    best = res
            return best.x, float(best.fun)

        x_opt, mse = solve(1.0)
        mu_opt, var_opt = mean_var(x_opt)
        pareto = []
        for w in weights:
            xw, _ = solve(float(w))
            muw, varw = mean_var(xw)
            pareto.append([w, muw, varw,
                           varw + (muw - target) ** 2] + list(xw))
        # Reference points: mean-only optimum distance and min variance.
        x_var, _ = solve(1e-9)
        mu_var, var_min = mean_var(x_var)
        fields = ["factors", "target", "meanAtOpt", "varAtOpt",
                  "sdAtOpt", "mseAtOpt", "biasAtOpt", "minVar",
                  "meanAtMinVar", "pareto"]
        row = {"factors": num(k), "target": num(target),
               "meanAtOpt": num(mu_opt), "varAtOpt": num(var_opt),
               "sdAtOpt": num(math.sqrt(var_opt)), "mseAtOpt": num(mse),
               "biasAtOpt": num(mu_opt - target),
               "minVar": num(var_min), "meanAtMinVar": num(mu_var),
               "pareto": np.array(pareto)}
        return multi_out(it, [x_opt.reshape(1, -1),
                              StructArray(fields, [[row]])])

    return {"robustparam": (
        robustparam,
        "[x, info] = robustparam(betaMean, betaLogVar, target, "
        "'Bound', 1, 'Weights', w)\n"
        "طراحی استوار پارامتر با پاسخ دوگانه (Vining-Myers): betaMean و "
        "betaLogVar ضریب‌های مدل درجه‌دو میانگین و لگاریتم واریانس در "
        "عامل‌های کدشده‌اند (ترتیب: ثابت، خطی، مربعی، برهم‌کنش دوبه‌دو). "
        "نقطهٔ کار در جعبهٔ [-Bound,Bound]^k کمینه‌کنندهٔ "
        "MSE = Var + (mean-target)^2 با بهینه‌سازی چندآغازهٔ قطعی "
        "یافت می‌شود. info میانگین و واریانس و MSE بهینه، کمینهٔ واریانس "
        "ممکن و جدول پارتو [weight mean var mse x...] برای وزن‌های "
        "جریمهٔ انحراف از هدف را دارد.\n"
        "مثال: [x, info] = robustparam([10 2 0 0.5 0 0], "
        "[0 1 0 0 0 0], 10)",
        (-1, 2), "جعبه‌ابزار مهندسی صنایع")}
