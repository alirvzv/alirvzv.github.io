"""Phase 528: six-sigma process metrics, extended (sixsigma2).

Stronger sibling of sixsigma: a multi-step process matrix
[defects units opportunities] per step yields per-step DPU, DPMO,
first-pass yield and sigma level, rolled throughput yield (product
of step yields), normalized yield, overall DPMO and Zbench, an exact
Poisson confidence interval for the overall DPMO, and the defect
budget for a target sigma level.  Sigma level uses the conventional
1.5 shift; Zlt (unshifted) is reported alongside.
"""
import math

import numpy as np
from scipy import stats as _st


def _sigma_from_dpmo(dpmo):
    if dpmo <= 0:
        return float("inf")
    if dpmo >= 1e6:
        return float("-inf")
    return float(_st.norm.ppf(1 - dpmo / 1e6)) + 1.5


def register(H):
    EvalError = H["EvalError"]
    multi_out = H["multi_out"]
    StructArray = H["StructArray"]

    def num(x):
        return np.array([[float(x)]])

    def sixsigma2(it, a):
        if len(a) < 1:
            raise EvalError(
                "sixsigma2 ورودی می‌خواهد: [tbl, info] = "
                "sixsigma2([defects units opportunities; ...])")
        data = H["as_array"](a[0])
        if isinstance(data, str):
            raise EvalError("sixsigma2: data ماتریس عددی است")
        data = np.asarray(data, dtype=float)
        if data.ndim != 2 or data.shape[1] not in (2, 3) or not np.all(
                np.isfinite(data)):
            raise EvalError(
                "sixsigma2: هر سطر [defects units] یا "
                "[defects units opportunities] است")
        if data.shape[1] == 2:
            data = np.column_stack([data, np.ones(data.shape[0])])
        defects, units, opps = data[:, 0], data[:, 1], data[:, 2]
        if np.any(defects < 0) or np.any(
                np.abs(defects - np.round(defects)) > 1e-9):
            raise EvalError("sixsigma2: defects شمار صحیح نامنفی است")
        if np.any(units <= 0) or np.any(opps <= 0):
            raise EvalError(
                "sixsigma2: units و opportunities مثبت‌اند")
        if np.any(defects > units * opps):
            raise EvalError(
                "sixsigma2: defects از units*opportunities بیشتر "
                "نمی‌شود")
        opts = H["name_value"]("sixsigma2", a[1:],
                               ["TargetSigma", "Alpha"])
        target_sigma = 6.0
        alpha = 0.05
        for name in ("TargetSigma", "Alpha"):
            if name in opts:
                try:
                    val = float(H["scalar"](opts[name]))
                except EvalError:
                    raise EvalError(
                        f"sixsigma2: {name} اسکالر است") from None
                if name == "TargetSigma":
                    target_sigma = val
                else:
                    alpha = val
        if not 0 < target_sigma <= 10:
            raise EvalError("sixsigma2: TargetSigma میان 0 و 10 است")
        if not 0 < alpha < 1:
            raise EvalError("sixsigma2: Alpha میان 0 و 1 است")

        dpu = defects / units
        dpmo = defects / (units * opps) * 1e6
        # First-pass yield per step: Poisson model exp(-DPU), and the
        # opportunity yield 1 - DPMO/1e6.
        fpy = np.exp(-dpu)
        opp_yield = 1 - dpmo / 1e6
        sigma_step = np.array([_sigma_from_dpmo(v) for v in dpmo])
        tbl = np.column_stack([defects, units, opps, dpu, dpmo, fpy,
                               opp_yield, sigma_step])
        rty = float(np.prod(fpy))
        n_steps = data.shape[0]
        norm_yield = rty ** (1.0 / n_steps)
        total_def = float(defects.sum())
        total_opp = float(np.sum(units * opps))
        dpmo_all = total_def / total_opp * 1e6
        sigma_all = _sigma_from_dpmo(dpmo_all)
        z_lt = sigma_all - 1.5
        # Exact Poisson CI for the defect count -> DPMO CI.
        if total_def > 0:
            lo_c = 0.5 * _st.chi2.ppf(alpha / 2, 2 * total_def)
        else:
            lo_c = 0.0
        hi_c = 0.5 * _st.chi2.ppf(1 - alpha / 2, 2 * (total_def + 1))
        dpmo_ci = [lo_c / total_opp * 1e6, hi_c / total_opp * 1e6]
        sigma_ci = [_sigma_from_dpmo(dpmo_ci[1]),
                    _sigma_from_dpmo(dpmo_ci[0])]
        # Defect budget at the target sigma over the same opportunity
        # volume, and the reduction factor needed.
        dpmo_target = (1 - _st.norm.cdf(target_sigma - 1.5)) * 1e6
        budget = dpmo_target / 1e6 * total_opp
        fields = ["steps", "totalDefects", "totalOpportunities",
                  "DPMO", "sigmaLevel", "Zlt", "Zbench", "RTY",
                  "normalizedYield", "dpmoCI", "sigmaCI",
                  "targetSigma", "dpmoAtTarget", "defectBudget",
                  "reductionFactor"]
        row = {"steps": num(n_steps), "totalDefects": num(total_def),
               "totalOpportunities": num(total_opp),
               "DPMO": num(dpmo_all), "sigmaLevel": num(sigma_all),
               "Zlt": num(z_lt), "Zbench": num(z_lt),
               "RTY": num(rty), "normalizedYield": num(norm_yield),
               "dpmoCI": np.array([dpmo_ci]),
               "sigmaCI": np.array([sigma_ci]),
               "targetSigma": num(target_sigma),
               "dpmoAtTarget": num(dpmo_target),
               "defectBudget": num(budget),
               "reductionFactor": num(
                   total_def / budget if budget > 0 else float("inf"))}
        return multi_out(it, [tbl, StructArray(fields, [[row]])])

    return {"sixsigma2": (
        sixsigma2,
        "[tbl, info] = sixsigma2(data, 'TargetSigma', 6, 'Alpha', "
        "0.05)\n"
        "سنجه‌های شش‌سیگمای فرایند چندگامه (گونهٔ قوی‌تر sixsigma): هر "
        "سطر data برابر [defects units opportunities] یک گام است "
        "(opportunities پیش‌فرض 1). ستون‌های tbl برابر [defects units "
        "opportunities DPU DPMO FPY oppYield sigma] با FPY = exp(-DPU) "
        "است. info بازده عبور کلی RTY (حاصل‌ضرب FPY گام‌ها)، بازده "
        "نرمال‌شده، DPMO و سطح سیگمای کل با شیفت 1.5 و Zlt بی‌شیفت، "
        "فاصلهٔ اطمینان دقیق پواسونی DPMO و سیگما و بودجهٔ نقص مجاز در "
        "TargetSigma و ضریب کاهش لازم را دارد.\n"
        "مثال: [tbl, info] = sixsigma2([12 1000 5; 8 1000 3])",
        (-1, 2), "جعبه‌ابزار مهندسی صنایع")}
