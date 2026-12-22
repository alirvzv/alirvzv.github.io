"""Phase 530: Quality Function Deployment, House of Quality (qfd).

Customer-requirement weights w (m) and the relationship matrix R
(m x n, standard 0/1/3/9 scale) give absolute technical importance
w'R and its percentage ranking.  The planning matrix adjusts the
weights by improvement ratio (planned/current) and sales point
before the technical ranking.  The roof correlation matrix C
(n x n in [-1, 1]) is mined for conflicts: strongly negative pairs
whose combined relative importance is high, and for synergies.
Difficulty ratings, when given, produce a priority score
relative-importance / difficulty.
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

    def mat(v, what):
        a = H["as_array"](v)
        if isinstance(a, str):
            raise EvalError(f"qfd: {what} ماتریس عددی است")
        a = np.asarray(a, dtype=float)
        if a.size == 0 or not np.all(np.isfinite(a)):
            raise EvalError(f"qfd: {what} ناتهی و متناهی است")
        return a

    def vec(v, what, m):
        a = mat(v, what)
        if min(a.shape) != 1 or a.size != m:
            raise EvalError(f"qfd: {what} بردار {m}تایی است")
        return a.ravel()

    def qfd(it, a):
        if len(a) < 2:
            raise EvalError(
                "qfd دو ورودی می‌خواهد: [tbl, info] = qfd(w, R, "
                "'Roof', C)")
        wmat = mat(a[0], "w")
        if min(wmat.shape) != 1:
            raise EvalError("qfd: w بردار وزن خواسته‌های مشتری است")
        w = wmat.ravel()
        if np.any(w <= 0):
            raise EvalError("qfd: وزن‌های مشتری مثبت‌اند")
        R = mat(a[1], "R")
        if R.ndim != 2 or R.shape[0] != w.size:
            raise EvalError(
                "qfd: R ماتریس رابطه با سطرهای هم‌شمار w است")
        m, n = R.shape
        opts = H["name_value"](
            "qfd", a[2:],
            ["Roof", "Current", "Planned", "SalesPoint", "Difficulty",
             "Scale"])
        scale = H["text_of"](opts.get("Scale", "standard"))
        if scale is None or scale.strip().lower() not in (
                "standard", "any"):
            raise EvalError("qfd: Scale یکی از 'standard' و 'any' است")
        if scale.strip().lower() == "standard":
            allowed = np.isin(R, [0, 1, 3, 9])
            if not np.all(allowed):
                raise EvalError(
                    "qfd: در مقیاس استاندارد درایه‌های R فقط 0 و 1 و 3 "
                    "و 9‌اند؛ برای مقیاس دیگر 'Scale','any'")
        elif np.any(R < 0):
            raise EvalError("qfd: درایه‌های R نامنفی‌اند")
        if np.all(R == 0):
            raise EvalError("qfd: ماتریس رابطه همه‌صفر است")

        # Planning matrix: adjusted customer weights.
        adj = w.copy()
        ratio = np.ones(m)
        if "Current" in opts or "Planned" in opts:
            if not ("Current" in opts and "Planned" in opts):
                raise EvalError(
                    "qfd: Current و Planned با هم می‌آیند")
            cur = vec(opts["Current"], "Current", m)
            plan = vec(opts["Planned"], "Planned", m)
            if np.any(cur <= 0) or np.any(plan <= 0):
                raise EvalError(
                    "qfd: نمره‌های Current و Planned مثبت‌اند")
            ratio = plan / cur
            adj = adj * ratio
        if "SalesPoint" in opts:
            sp = vec(opts["SalesPoint"], "SalesPoint", m)
            if np.any(sp <= 0):
                raise EvalError("qfd: SalesPoint مثبت است")
            adj = adj * sp
        adj_norm = adj / adj.sum()

        abs_imp = adj @ R
        rel_imp = 100 * abs_imp / abs_imp.sum()
        order = np.argsort(-abs_imp, kind="stable")
        rank = np.empty(n)
        rank[order] = np.arange(1, n + 1)
        difficulty = np.full(n, float("nan"))
        if "Difficulty" in opts:
            difficulty = vec(opts["Difficulty"], "Difficulty", n)
            if np.any(difficulty <= 0):
                raise EvalError("qfd: Difficulty مثبت است")
        priority = (rel_imp / difficulty
                    if "Difficulty" in opts else rel_imp.copy())

        conflict_score = np.zeros(n)
        conflicts = []
        synergies = []
        if "Roof" in opts:
            C = mat(opts["Roof"], "Roof")
            if C.shape != (n, n):
                raise EvalError(
                    "qfd: Roof ماتریس همبستگی n×n مشخصه‌های فنی است")
            if np.any(np.abs(C) > 1):
                raise EvalError("qfd: درایه‌های Roof میان ‎-1 و 1‌اند")
            if not np.allclose(C, C.T, atol=1e-9):
                raise EvalError("qfd: Roof متقارن است")
            for i, j in itertools.combinations(range(n), 2):
                combined = rel_imp[i] + rel_imp[j]
                if C[i, j] <= -0.5:
                    conflicts.append([i + 1, j + 1, C[i, j], combined])
                    conflict_score[i] += -C[i, j] * rel_imp[j]
                    conflict_score[j] += -C[i, j] * rel_imp[i]
                elif C[i, j] >= 0.5:
                    synergies.append([i + 1, j + 1, C[i, j], combined])
            conflicts.sort(key=lambda r: -r[3])
            synergies.sort(key=lambda r: -r[3])
        tbl = np.column_stack([abs_imp, rel_imp, rank, conflict_score,
                               difficulty, priority])
        fields = ["customerReqs", "technicalReqs", "topTechnical",
                  "adjustedWeights", "improvementRatios", "conflicts",
                  "synergies", "conflictCount"]
        row = {"customerReqs": num(m), "technicalReqs": num(n),
               "topTechnical": num(int(order[0]) + 1),
               "adjustedWeights": adj_norm.reshape(1, -1),
               "improvementRatios": ratio.reshape(1, -1),
               "conflicts": (np.array(conflicts) if conflicts
                             else np.empty((0, 4))),
               "synergies": (np.array(synergies) if synergies
                             else np.empty((0, 4))),
               "conflictCount": num(len(conflicts))}
        return multi_out(it, [tbl, StructArray(fields, [[row]])])

    return {"qfd": (
        qfd,
        "[tbl, info] = qfd(w, R, 'Roof', C, 'Current', cur, "
        "'Planned', plan, 'SalesPoint', sp, 'Difficulty', d)\n"
        "خانهٔ کیفیت QFD: w وزن خواسته‌های مشتری و R ماتریس رابطهٔ "
        "خواسته×مشخصهٔ فنی با مقیاس استاندارد 0/1/3/9 است "
        "('Scale','any' مقیاس آزاد نامنفی می‌پذیرد). وزن‌ها با نسبت "
        "بهبود Planned/Current و نقطهٔ فروش SalesPoint تعدیل و "
        "نرمال می‌شوند؛ ستون‌های tbl برای هر مشخصهٔ فنی [اهمیت مطلق "
        "درصد نسبی رتبه نمرهٔ تعارض سقف دشواری اولویت] است و اولویت "
        "درصد نسبی تقسیم بر دشواری است. سقف Roof همبستگی متقارن "
        "‎[-1,1]‎ است و info جفت‌های متعارض (همبستگی <= -0.5) و هم‌افزا "
        "(>= 0.5) را با اهمیت ترکیبی مرتب‌شده گزارش می‌کند.\n"
        "مثال: [tbl, info] = qfd([5 3 4], [9 1 3; 3 9 1; 1 3 9])",
        (-1, 2), "جعبه‌ابزار مهندسی صنایع")}
