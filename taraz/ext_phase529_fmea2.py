"""Phase 529: FMEA risk analysis, extended (fmea2).

Stronger sibling of the core fmea: besides RPN = S*O*D it reports
criticality S*O, a weighted geometric RPN (weights for S/O/D,
normalized to the 0..1000 scale), Pareto share of total RPN,
severity-first action flags (S >= 9 always acts, whatever the RPN),
duplicate-RPN ambiguity, exact score-uncertainty propagation
(each score triangular over {s-1, s, s+1}: expected RPN and
P(RPN > threshold) by 27-point enumeration), and, when six columns
[S O D S' O' D'] are given, the residual risk after actions.
"""
import itertools
import math

import numpy as np


def register(H):
    EvalError = H["EvalError"]
    multi_out = H["multi_out"]
    StructArray = H["StructArray"]

    def num(x):
        return np.array([[float(x)]])

    def fmea2(it, a):
        if len(a) < 1:
            raise EvalError(
                "fmea2 ورودی می‌خواهد: [tbl, info] = fmea2(M) با "
                "سطرهای [S O D] یا [S O D S2 O2 D2]")
        data = H["as_array"](a[0])
        if isinstance(data, str):
            raise EvalError("fmea2: M ماتریس عددی است")
        data = np.asarray(data, dtype=float)
        if data.ndim != 2 or data.shape[1] not in (3, 6) or not np.all(
                np.isfinite(data)):
            raise EvalError(
                "fmea2: هر سطر [S O D] یا [S O D S2 O2 D2] است")
        if np.any(data < 1) or np.any(data > 10) or np.any(
                np.abs(data - np.round(data)) > 1e-9):
            raise EvalError(
                "fmea2: هر نمره صحیح میان 1 و 10 است")
        opts = H["name_value"]("fmea2", a[1:],
                               ["Threshold", "Weights", "Uncertainty"])
        threshold = 100.0
        weights = np.array([1.0, 1.0, 1.0])
        uncertainty = 1.0
        if "Threshold" in opts:
            try:
                threshold = float(H["scalar"](opts["Threshold"]))
            except EvalError:
                raise EvalError(
                    "fmea2: Threshold اسکالر است") from None
            if not 0 < threshold <= 1000:
                raise EvalError("fmea2: Threshold میان 0 و 1000 است")
        if "Weights" in opts:
            w = H["as_array"](opts["Weights"])
            if isinstance(w, str):
                raise EvalError("fmea2: Weights بردار عددی است")
            w = np.asarray(w, dtype=float)
            if w.size != 3 or min(w.shape) != 1 or np.any(w <= 0) \
                    or not np.all(np.isfinite(w)):
                raise EvalError(
                    "fmea2: Weights سه وزن مثبت [wS wO wD] است")
            weights = w.ravel()
        if "Uncertainty" in opts:
            try:
                uncertainty = float(H["scalar"](opts["Uncertainty"]))
            except EvalError:
                raise EvalError(
                    "fmea2: Uncertainty اسکالر است") from None
            if uncertainty not in (0.0, 1.0):
                raise EvalError("fmea2: Uncertainty صفر یا یک است")
        weights = weights / weights.sum()

        S, O, D = data[:, 0], data[:, 1], data[:, 2]
        rpn = S * O * D
        crit = S * O
        wrpn = 1000.0 * (S / 10) ** weights[0] * (O / 10) ** weights[1] \
            * (D / 10) ** weights[2]
        order = np.argsort(-rpn, kind="stable")
        rank = np.empty(data.shape[0], dtype=float)
        rank[order] = np.arange(1, data.shape[0] + 1)
        share = rpn / rpn.sum()
        cum_sorted = np.cumsum(share[order])
        cum = np.empty_like(cum_sorted)
        cum[order] = cum_sorted
        flag = ((rpn >= threshold) | (S >= 9)).astype(float)
        # Exact uncertainty propagation: triangular {s-1,s,s+1}.
        exp_rpn = np.empty(data.shape[0])
        p_over = np.empty(data.shape[0])
        for i in range(data.shape[0]):
            if not uncertainty:
                exp_rpn[i] = rpn[i]
                p_over[i] = 1.0 if rpn[i] > threshold else 0.0
                continue
            dists = []
            for s in (S[i], O[i], D[i]):
                vals = {}
                for dv, pr in ((-1, 0.25), (0, 0.5), (1, 0.25)):
                    v = min(10.0, max(1.0, s + dv))
                    vals[v] = vals.get(v, 0.0) + pr
                dists.append(list(vals.items()))
            e = 0.0
            po = 0.0
            for (sv, ps), (ov, po_), (dv, pd) in itertools.product(
                    *dists):
                prob = ps * po_ * pd
                val = sv * ov * dv
                e += prob * val
                if val > threshold:
                    po += prob
            exp_rpn[i], p_over[i] = e, po
        cols = [S, O, D, rpn, crit, wrpn, rank, 100 * cum, flag,
                exp_rpn, p_over]
        residual = None
        if data.shape[1] == 6:
            rpn2 = data[:, 3] * data[:, 4] * data[:, 5]
            cols.append(rpn2)
            cols.append(100 * (1 - rpn2 / rpn))
            residual = rpn2
        tbl = np.column_stack(cols)
        # Duplicate RPN values with different (S,O,D) profiles.
        seen = {}
        dup = 0
        for i in range(data.shape[0]):
            key = rpn[i]
            profile = (S[i], O[i], D[i])
            if key in seen and profile not in seen[key]:
                dup += 1
                seen[key].add(profile)
            else:
                seen.setdefault(key, {profile})
        fields = ["modes", "totalRPN", "maxRPN", "topMode",
                  "actionCount", "severityGateCount",
                  "duplicateRpnProfiles", "paretoModes80",
                  "residualTotalRPN", "reductionPct"]
        pareto80 = int(np.argmax(cum_sorted >= 0.8)) + 1
        row = {"modes": num(data.shape[0]), "totalRPN": num(rpn.sum()),
               "maxRPN": num(rpn.max()),
               "topMode": num(int(order[0]) + 1),
               "actionCount": num(flag.sum()),
               "severityGateCount": num((S >= 9).sum()),
               "duplicateRpnProfiles": num(dup),
               "paretoModes80": num(pareto80),
               "residualTotalRPN": num(
                   residual.sum() if residual is not None
                   else float("nan")),
               "reductionPct": num(
                   100 * (1 - residual.sum() / rpn.sum())
                   if residual is not None else float("nan"))}
        return multi_out(it, [tbl, StructArray(fields, [[row]])])

    return {"fmea2": (
        fmea2,
        "[tbl, info] = fmea2(M, 'Threshold', 100, 'Weights', [wS wO "
        "wD], 'Uncertainty', 1)\n"
        "تحلیل خطر FMEA گسترده (گونهٔ قوی‌تر fmea): هر سطر M برابر "
        "[S O D] یا با نمره‌های پس از اقدام [S O D S2 O2 D2] است "
        "(نمرهٔ صحیح 1 تا 10). ستون‌های tbl برابر [S O D RPN S*O "
        "weightedRPN rank cumPct flag expectedRPN pOver] و با شش ستون "
        "دو ستون RPN پس از اقدام و درصد کاهش افزوده می‌شود. "
        "weightedRPN میانگین هندسی وزن‌دار روی مقیاس 1000 است؛ flag "
        "برای RPN >= Threshold یا شدت S >= 9 (دروازهٔ شدت، مستقل از "
        "RPN) یک است. عدم‌قطعیت نمره مثلثی روی {s-1,s,s+1} دقیق "
        "منتشر می‌شود (شمارش 27 نقطه) و info شمار پروفایل‌های هم-RPN "
        "ناهم‌ریخت و شمار حالت‌های پارتوی 80٪ را نیز دارد.\n"
        "مثال: [tbl, info] = fmea2([9 3 4; 5 6 3; 7 2 8])",
        (-1, 2), "جعبه‌ابزار مهندسی صنایع")}
