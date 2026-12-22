"""Phase 524: split-plot design and two-strata analysis (splitplot).

Analysis mode: splitplot(data) with rows [block A B y], A the
whole-plot factor, B the subplot factor, balanced r blocks x a x b.
The ANOVA keeps the two error strata apart: A is tested against
Error(a) = Block x A, B and A x B against Error(b).  Standard
errors of mean differences are reported for the three comparison
types (two A means, two B means, two cells differing in A), the
last using the combined-strata formula with Satterthwaite df.
Design mode: splitplot(a, b, r, 'Seed', s) returns a randomized
layout [block A B runOrder] respecting the restriction (whole plots
randomized within blocks, subplots within whole plots).
"""
import math

import numpy as np
from scipy import stats as _st


def register(H):
    EvalError = H["EvalError"]
    multi_out = H["multi_out"]
    StructArray = H["StructArray"]

    def num(x):
        return np.array([[float(x)]])

    def design(a):
        vals = []
        for v in a[:3]:
            try:
                vals.append(float(H["scalar"](v)))
            except EvalError:
                raise EvalError(
                    "splitplot: در حالت طرح a و b و r اسکالرند") from None
        na, nb, r = vals
        if any(v != int(v) for v in vals) or na < 2 or nb < 2 or r < 1:
            raise EvalError(
                "splitplot: a و b صحیح دست‌کم 2 و r دست‌کم 1 است")
        na, nb, r = int(na), int(nb), int(r)
        opts = H["name_value"]("splitplot", a[3:], ["Seed"])
        seed = 1
        if "Seed" in opts:
            try:
                seed = float(H["scalar"](opts["Seed"]))
            except EvalError:
                raise EvalError("splitplot: Seed اسکالر است") from None
            if seed != int(seed) or seed < 0:
                raise EvalError("splitplot: Seed صحیح نامنفی است")
            seed = int(seed)
        rng = np.random.default_rng(seed)
        rows = []
        for blk in range(1, r + 1):
            for av in rng.permutation(na) + 1:
                for bv in rng.permutation(nb) + 1:
                    rows.append([blk, av, bv])
        layout = np.array(rows, dtype=float)
        layout = np.column_stack(
            [layout, np.arange(1, layout.shape[0] + 1)])
        fields = ["mode", "blocks", "aLevels", "bLevels", "runs",
                  "wholePlots"]
        row = {"mode": "design", "blocks": num(r),
               "aLevels": num(na), "bLevels": num(nb),
               "runs": num(layout.shape[0]),
               "wholePlots": num(r * na)}
        return layout, StructArray(fields, [[row]])

    def analysis(data):
        if data.ndim != 2 or data.shape[1] != 4 or not np.all(
                np.isfinite(data)):
            raise EvalError(
                "splitplot: data سطرهای [block A B y] متناهی است")
        blocks = np.unique(data[:, 0])
        alev = np.unique(data[:, 1])
        blev = np.unique(data[:, 2])
        r, na, nb = blocks.size, alev.size, blev.size
        if r < 2 or na < 2 or nb < 2:
            raise EvalError(
                "splitplot: دست‌کم دو بلوک و دو سطح از هر عامل لازم "
                "است")
        if data.shape[0] != r * na * nb:
            raise EvalError(
                "splitplot: طرح متوازن r*a*b اجرا می‌خواهد")
        Y = np.empty((r, na, nb))
        seen = set()
        bidx = {v: i for i, v in enumerate(blocks)}
        aidx = {v: i for i, v in enumerate(alev)}
        cidx = {v: i for i, v in enumerate(blev)}
        for row in data:
            key = (row[0], row[1], row[2])
            if key in seen:
                raise EvalError(
                    "splitplot: خانهٔ تکراری در طرح متوازن نیست")
            seen.add(key)
            Y[bidx[row[0]], aidx[row[1]], cidx[row[2]]] = row[3]
        grand = Y.mean()
        blk_m = Y.mean(axis=(1, 2))
        a_m = Y.mean(axis=(0, 2))
        b_m = Y.mean(axis=(0, 1))
        wp_m = Y.mean(axis=2)          # block x A
        ab_m = Y.mean(axis=0)          # A x B
        ss_blk = na * nb * float(np.sum((blk_m - grand) ** 2))
        ss_a = r * nb * float(np.sum((a_m - grand) ** 2))
        ss_ea = nb * float(np.sum(
            (wp_m - blk_m[:, None] - a_m[None, :] + grand) ** 2))
        ss_b = r * na * float(np.sum((b_m - grand) ** 2))
        ss_ab = r * float(np.sum(
            (ab_m - a_m[:, None] - b_m[None, :] + grand) ** 2))
        ss_tot = float(np.sum((Y - grand) ** 2))
        ss_eb = ss_tot - ss_blk - ss_a - ss_ea - ss_b - ss_ab
        df = [r - 1, na - 1, (r - 1) * (na - 1), nb - 1,
              (na - 1) * (nb - 1), na * (r - 1) * (nb - 1)]
        ss = [ss_blk, ss_a, ss_ea, ss_b, ss_ab, max(ss_eb, 0.0)]
        ms = [s / d for s, d in zip(ss, df)]
        def ftest(i, den):
            if ms[den] <= 0:
                return float("nan"), float("nan")
            f = ms[i] / ms[den]
            return f, float(_st.f.sf(f, df[i], df[den]))
        f_a, p_a = ftest(1, 2)
        f_b, p_b = ftest(3, 5)
        f_ab, p_ab = ftest(4, 5)
        nan = float("nan")
        tbl = np.array([
            [ss[0], df[0], ms[0], nan, nan],
            [ss[1], df[1], ms[1], f_a, p_a],
            [ss[2], df[2], ms[2], nan, nan],
            [ss[3], df[3], ms[3], f_b, p_b],
            [ss[4], df[4], ms[4], f_ab, p_ab],
            [ss[5], df[5], ms[5], nan, nan],
            [ss_tot, r * na * nb - 1, nan, nan, nan]])
        # Variance components and comparison standard errors.
        var_eb = ms[5]
        var_wp = max(0.0, (ms[2] - ms[5]) / nb)
        se_a = math.sqrt(2 * ms[2] / (r * nb))
        se_b = math.sqrt(2 * ms[5] / (r * na))
        se_b_within_a = math.sqrt(2 * ms[5] / r)
        comb = ms[2] + (nb - 1) * ms[5]
        se_cell_diff_a = math.sqrt(2 * comb / (r * nb))
        df_satt = (comb ** 2
                   / (ms[2] ** 2 / df[2]
                      + ((nb - 1) * ms[5]) ** 2 / df[5]))
        fields = ["mode", "blocks", "aLevels", "bLevels", "pA", "pB",
                  "pAB", "msErrorA", "msErrorB", "varWholePlot",
                  "varSubplot", "seAMeans", "seBMeans",
                  "seBWithinA", "seCellDiffA", "dfSatterthwaite",
                  "aMeans", "bMeans"]
        row = {"mode": "analysis", "blocks": num(r),
               "aLevels": num(na), "bLevels": num(nb),
               "pA": num(p_a), "pB": num(p_b), "pAB": num(p_ab),
               "msErrorA": num(ms[2]), "msErrorB": num(ms[5]),
               "varWholePlot": num(var_wp), "varSubplot": num(var_eb),
               "seAMeans": num(se_a), "seBMeans": num(se_b),
               "seBWithinA": num(se_b_within_a),
               "seCellDiffA": num(se_cell_diff_a),
               "dfSatterthwaite": num(df_satt),
               "aMeans": a_m.reshape(1, -1),
               "bMeans": b_m.reshape(1, -1)}
        return tbl, StructArray(fields, [[row]])

    def splitplot(it, a):
        if len(a) == 0:
            raise EvalError(
                "splitplot ورودی می‌خواهد: [tbl, info] = "
                "splitplot(data) یا splitplot(a, b, r)")
        first = H["as_array"](a[0])
        if isinstance(first, str):
            raise EvalError("splitplot: ورودی عددی است")
        first = np.asarray(first, dtype=float)
        if first.size == 1:
            if len(a) < 3:
                raise EvalError(
                    "splitplot: حالت طرح سه اسکالر a و b و r می‌خواهد")
            tbl, info = design(a)
        else:
            if len(a) != 1:
                raise EvalError(
                    "splitplot: حالت تحلیل یک ماتریس data می‌خواهد")
            tbl, info = analysis(first)
        return multi_out(it, [tbl, info])

    return {"splitplot": (
        splitplot,
        "[tbl, info] = splitplot(data)  یا  [layout, info] = "
        "splitplot(a, b, r, 'Seed', s)\n"
        "کرت خردشده: در حالت تحلیل data سطرهای [block A B y] متوازن است "
        "(A عامل کرت اصلی و B عامل کرت فرعی) و جدول آنالیز واریانس "
        "دولایه سطرهای بلوک، A، خطای (a)، B، A×B، خطای (b) و کل با "
        "ستون‌های [SS df MS F p] دارد؛ A با خطای (a) و B و A×B با خطای "
        "(b) آزموده می‌شوند. info مؤلفه‌های واریانس و خطای معیار مقایسهٔ "
        "میانگین‌های A و B و خانه‌های ناهم-A (با درجهٔ آزادی "
        "Satterthwaite) را دارد. در حالت طرح چیدمان تصادفی [block A B "
        "runOrder] با رعایت محدودیت تصادفی‌سازی ساخته می‌شود.\n"
        "مثال: [layout, info] = splitplot(2, 3, 4, 'Seed', 1)",
        (-1, 2), "جعبه‌ابزار مهندسی صنایع")}
