"""Phase 520: measurement system analysis, crossed Gage R&R (msastudy).

Balanced crossed design in long form [part operator value].  Two-way
random-effects ANOVA with interaction; variance components
    repeatability (EV^2)      = MSE
    interaction               = (MSAB - MSE)/r
    operator (AV^2)           = (MSB - MSAB)/(p*r)
    part (PV^2)               = (MSA - MSAB)/(o*r)
negative components truncated at zero (AIAG practice).  GRR combines
repeatability and reproducibility (operator + interaction); %study
uses the 6-sigma spread ratio (same as the sigma ratio), %tolerance
uses 6*sigma_GRR / tolerance when a tolerance width is given, and
ndc = trunc(1.41 * PV / GRR).  F tests use the interaction mean
square as denominator for the main effects.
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

    def msastudy(it, a):
        if len(a) < 1:
            raise EvalError(
                "msastudy ورودی می‌خواهد: [tbl, info] = "
                "msastudy(data, 'Tolerance', 0.5) با ستون‌های "
                "[part operator value]")
        data = H["as_array"](a[0])
        if isinstance(data, str):
            raise EvalError("msastudy: data ماتریس عددی است")
        data = np.asarray(data, dtype=float)
        if data.ndim != 2 or data.shape[1] != 3 or not np.all(
                np.isfinite(data)):
            raise EvalError(
                "msastudy: data سطرهای [part operator value] متناهی "
                "است")
        opts = H["name_value"]("msastudy", a[1:], ["Tolerance"])
        tol = None
        if "Tolerance" in opts:
            try:
                tol = float(H["scalar"](opts["Tolerance"]))
            except EvalError:
                raise EvalError(
                    "msastudy: Tolerance اسکالر است") from None
            if not (math.isfinite(tol) and tol > 0):
                raise EvalError(
                    "msastudy: Tolerance پهنای مثبت مشخصه است")
        parts = np.unique(data[:, 0])
        ops = np.unique(data[:, 1])
        p, o = parts.size, ops.size
        if p < 2 or o < 2:
            raise EvalError(
                "msastudy: دست‌کم دو قطعه و دو اپراتور لازم است")
        cells = {}
        for row in data:
            cells.setdefault((row[0], row[1]), []).append(row[2])
        if len(cells) != p * o:
            raise EvalError(
                "msastudy: هر ترکیب قطعه×اپراتور باید اندازه‌گیری "
                "داشته باشد (طرح ضربدری متوازن)")
        reps = {len(v) for v in cells.values()}
        if len(reps) != 1:
            raise EvalError(
                "msastudy: شمار تکرار هر خانه باید برابر باشد")
        r = reps.pop()
        if r < 2:
            raise EvalError(
                "msastudy: دست‌کم دو تکرار در هر خانه لازم است تا "
                "تکرارپذیری از برهم‌کنش جدا شود")
        Y = np.empty((p, o, r))
        for i, pv in enumerate(parts):
            for j, ov in enumerate(ops):
                Y[i, j] = cells[(pv, ov)]
        grand = Y.mean()
        part_m = Y.mean(axis=(1, 2))
        op_m = Y.mean(axis=(0, 2))
        cell_m = Y.mean(axis=2)
        ss_part = o * r * float(np.sum((part_m - grand) ** 2))
        ss_op = p * r * float(np.sum((op_m - grand) ** 2))
        ss_int = r * float(np.sum(
            (cell_m - part_m[:, None] - op_m[None, :] + grand) ** 2))
        ss_err = float(np.sum((Y - cell_m[:, :, None]) ** 2))
        ss_tot = float(np.sum((Y - grand) ** 2))
        df = [p - 1, o - 1, (p - 1) * (o - 1), p * o * (r - 1)]
        ss = [ss_part, ss_op, ss_int, ss_err]
        ms = [s / d for s, d in zip(ss, df)]
        def ftest(num_i, den_i):
            if ms[den_i] <= 0:
                return float("nan"), float("nan")
            f = ms[num_i] / ms[den_i]
            return f, float(_st.f.sf(f, df[num_i], df[den_i]))
        f_part, p_part = ftest(0, 2)
        f_op, p_op = ftest(1, 2)
        f_int, p_int = ftest(2, 3)
        var_ev = ms[3]
        var_int = max(0.0, (ms[2] - ms[3]) / r)
        var_op = max(0.0, (ms[1] - ms[2]) / (p * r))
        var_part = max(0.0, (ms[0] - ms[2]) / (o * r))
        var_repro = var_op + var_int
        var_grr = var_ev + var_repro
        var_tot = var_grr + var_part
        if var_tot <= 0:
            raise EvalError(
                "msastudy: واریانس کل صفر است؛ اندازه‌گیری‌ها ثابت‌اند")
        sd = lambda v: math.sqrt(v)
        pct_study = 100 * sd(var_grr) / sd(var_tot)
        pct_tol = (100 * 6 * sd(var_grr) / tol
                   if tol is not None else float("nan"))
        ndc = (int(1.41 * sd(var_part) / sd(var_grr))
               if var_grr > 0 else 999)
        verdict = ("acceptable" if pct_study < 10 else
                   "marginal" if pct_study <= 30 else "unacceptable")
        var_comp = [var_part, var_op, var_int, var_ev]
        tbl = np.array([
            [ss[0], df[0], ms[0], f_part, p_part, var_comp[0],
             100 * sd(var_comp[0]) / sd(var_tot)],
            [ss[1], df[1], ms[1], f_op, p_op, var_comp[1],
             100 * sd(var_comp[1]) / sd(var_tot)],
            [ss[2], df[2], ms[2], f_int, p_int, var_comp[2],
             100 * sd(var_comp[2]) / sd(var_tot)],
            [ss[3], df[3], ms[3], float("nan"), float("nan"),
             var_comp[3], 100 * sd(var_comp[3]) / sd(var_tot)],
            [ss_tot, p * o * r - 1, float("nan"), float("nan"),
             float("nan"), var_tot, 100.0]])
        fields = ["nParts", "nOperators", "replicates", "EV",
                  "AV", "reproducibility", "GRR", "PV", "totalSD",
                  "pctStudyGRR", "pctToleranceGRR", "ndc", "verdict",
                  "interactionP"]
        row = {"nParts": num(p), "nOperators": num(o),
               "replicates": num(r), "EV": num(sd(var_ev)),
               "AV": num(sd(var_op)),
               "reproducibility": num(sd(var_repro)),
               "GRR": num(sd(var_grr)), "PV": num(sd(var_part)),
               "totalSD": num(sd(var_tot)),
               "pctStudyGRR": num(pct_study),
               "pctToleranceGRR": num(pct_tol), "ndc": num(ndc),
               "verdict": verdict, "interactionP": num(p_int)}
        return multi_out(it, [tbl, StructArray(fields, [[row]])])

    return {"msastudy": (
        msastudy,
        "[tbl, info] = msastudy(data, 'Tolerance', tol)\n"
        "تحلیل سیستم اندازه‌گیری گیج R&R ضربدری متوازن: data سطرهای "
        "[part operator value] است و هر خانه دست‌کم دو تکرار دارد. "
        "آنالیز واریانس دوسویه با برهم‌کنش و مؤلفه‌های واریانس (منفی "
        "بریده به صفر) تکرارپذیری EV و بازتولیدپذیری (اپراتور + "
        "برهم‌کنش) و GRR و قطعه PV را می‌سازد. سطرهای tbl به ترتیب "
        "قطعه، اپراتور، برهم‌کنش، خطا و کل با ستون‌های [SS df MS F p "
        "varComp pctStudy] و info درصد مطالعه و درصد تلرانس "
        "(6*GRR/tol) و ndc = trunc(1.41*PV/GRR) و حکم AIAG "
        "(acceptable زیر 10٪، marginal تا 30٪) را دارد.\n"
        "مثال: [tbl, info] = msastudy([1 1 10.0; 1 1 10.1; 1 2 10.2; "
        "1 2 10.1; 2 1 12.0; 2 1 12.1; 2 2 12.2; 2 2 12.1], "
        "'Tolerance', 2)",
        (-1, 2), "جعبه‌ابزار مهندسی صنایع")}
