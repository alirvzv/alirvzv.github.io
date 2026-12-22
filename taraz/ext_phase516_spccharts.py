"""Phase 516: unified SPC control charts (spccharts).

One entry point for the seven classical Shewhart charts.  Variable
charts take a subgroup matrix (rows = subgroups): 'xbar' pairs the
Xbar chart with the R chart, 'r' and 's' report the dispersion chart
itself (with the Xbar limits as companion).  Attribute charts take
counts: 'p'/'np' defectives, 'c'/'u' defects.  Constants A2, D3, D4,
A3, B3, B4, d2, c4 are the standard tabulated values (n = 2..25);
c4 is also available in closed form and the table agrees with it.
"""
import math

# n: (d2, A2, D3, D4, A3, B3, B4)  -- standard SPC constants.
_CONST = {
    2: (1.128, 1.880, 0.0, 3.267, 2.659, 0.0, 3.267),
    3: (1.693, 1.023, 0.0, 2.574, 1.954, 0.0, 2.568),
    4: (2.059, 0.729, 0.0, 2.282, 1.628, 0.0, 2.266),
    5: (2.326, 0.577, 0.0, 2.114, 1.427, 0.0, 2.089),
    6: (2.534, 0.483, 0.0, 2.004, 1.287, 0.030, 1.970),
    7: (2.704, 0.419, 0.076, 1.924, 1.182, 0.118, 1.882),
    8: (2.847, 0.373, 0.136, 1.864, 1.099, 0.185, 1.815),
    9: (2.970, 0.337, 0.184, 1.816, 1.032, 0.239, 1.761),
    10: (3.078, 0.308, 0.223, 1.777, 0.975, 0.284, 1.716),
    11: (3.173, 0.285, 0.256, 1.744, 0.927, 0.321, 1.679),
    12: (3.258, 0.266, 0.283, 1.717, 0.886, 0.354, 1.646),
    13: (3.336, 0.249, 0.307, 1.693, 0.850, 0.382, 1.618),
    14: (3.407, 0.235, 0.328, 1.672, 0.817, 0.406, 1.594),
    15: (3.472, 0.223, 0.347, 1.653, 0.789, 0.428, 1.572),
    16: (3.532, 0.212, 0.363, 1.637, 0.763, 0.448, 1.552),
    17: (3.588, 0.203, 0.378, 1.622, 0.739, 0.466, 1.534),
    18: (3.640, 0.194, 0.391, 1.608, 0.718, 0.482, 1.518),
    19: (3.689, 0.187, 0.403, 1.597, 0.698, 0.497, 1.503),
    20: (3.735, 0.180, 0.415, 1.585, 0.680, 0.510, 1.490),
    21: (3.778, 0.173, 0.425, 1.575, 0.663, 0.523, 1.477),
    22: (3.819, 0.167, 0.434, 1.566, 0.647, 0.534, 1.466),
    23: (3.858, 0.162, 0.443, 1.557, 0.633, 0.545, 1.455),
    24: (3.895, 0.157, 0.451, 1.548, 0.619, 0.555, 1.445),
    25: (3.931, 0.153, 0.459, 1.541, 0.606, 0.565, 1.435),
}


def _c4(n):
    return math.sqrt(2.0 / (n - 1)) * math.exp(
        math.lgamma(n / 2.0) - math.lgamma((n - 1) / 2.0))


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]
    multi_out = H["multi_out"]
    StructArray = H["StructArray"]

    def num(x):
        return np.array([[float(x)]])

    def mat(v, what):
        a = H["as_array"](v)
        if isinstance(a, str):
            raise EvalError(f"spccharts: {what} باید عددی باشد")
        a = np.asarray(a, dtype=float)
        if a.size == 0 or not np.all(np.isfinite(a)):
            raise EvalError(f"spccharts: {what} باید ناتهی و متناهی باشد")
        return a

    def finish(kind, stat, cl, lcl, ucl, extra):
        stat = np.asarray(stat, dtype=float).ravel()
        cl = np.broadcast_to(np.asarray(cl, dtype=float), stat.shape)
        lcl = np.broadcast_to(np.asarray(lcl, dtype=float), stat.shape)
        ucl = np.broadcast_to(np.asarray(ucl, dtype=float), stat.shape)
        out = ((stat < lcl) | (stat > ucl)).astype(float)
        tbl = np.column_stack([stat, cl, lcl, ucl, out])
        fields = ["type", "center", "sigmaWithin", "nSubgroups",
                  "subgroupSize", "outCount", "companionCenter",
                  "companionLCL", "companionUCL", "companionOutCount"]
        row = {"type": kind, "center": num(cl[0]),
               "sigmaWithin": num(extra.get("sigma", float("nan"))),
               "nSubgroups": num(stat.size),
               "subgroupSize": num(extra.get("n", float("nan"))),
               "outCount": num(out.sum()),
               "companionCenter": num(extra.get("cc", float("nan"))),
               "companionLCL": num(extra.get("clcl", float("nan"))),
               "companionUCL": num(extra.get("cucl", float("nan"))),
               "companionOutCount": num(extra.get("cout", float("nan")))}
        return tbl, StructArray(fields, [[row]])

    def spccharts(it, a):
        if len(a) not in (2, 3):
            raise EvalError(
                "spccharts دو یا سه ورودی می‌خواهد: "
                "[tbl, info] = spccharts(data, 'xbar') یا "
                "spccharts(d, 'p', n)")
        kind = H["text_of"](a[1])
        if kind is None or kind.strip().lower() not in (
                "xbar", "r", "s", "p", "np", "c", "u"):
            raise EvalError(
                "spccharts: نوع نمودار یکی از 'xbar' و 'r' و 's' و "
                "'p' و 'np' و 'c' و 'u' است")
        kind = kind.strip().lower()
        data = mat(a[0], "data")

        if kind in ("xbar", "r", "s"):
            if len(a) == 3:
                raise EvalError(
                    "spccharts: نمودار متغیر ورودی سوم نمی‌خواهد؛ "
                    "هر سطر data یک زیرگروه است")
            if data.ndim != 2 or data.shape[0] < 2 or data.shape[1] < 2:
                raise EvalError(
                    "spccharts: data ماتریس زیرگروه‌هاست: دست‌کم دو "
                    "سطر و اندازهٔ زیرگروه دست‌کم 2")
            m, n = data.shape
            if n > 25:
                raise EvalError(
                    "spccharts: اندازهٔ زیرگروه تا 25 پشتیبانی می‌شود")
            d2, A2, D3, D4, A3, B3, B4 = _CONST[n]
            xbar = data.mean(axis=1)
            rng = data.max(axis=1) - data.min(axis=1)
            sd = data.std(axis=1, ddof=1)
            grand, rbar, sbar = xbar.mean(), rng.mean(), sd.mean()
            sigma_r = rbar / d2
            sigma_s = sbar / _c4(n)
            if kind == "xbar":
                cl, half = grand, A2 * rbar
                cout = float(((rng < D3 * rbar)
                              | (rng > D4 * rbar)).sum())
                tbl, info = finish(kind, xbar, cl, cl - half, cl + half,
                                   {"sigma": sigma_r, "n": n,
                                    "cc": rbar, "clcl": D3 * rbar,
                                    "cucl": D4 * rbar, "cout": cout})
            elif kind == "r":
                cout = float(((xbar < grand - A2 * rbar)
                              | (xbar > grand + A2 * rbar)).sum())
                tbl, info = finish(kind, rng, rbar, D3 * rbar, D4 * rbar,
                                   {"sigma": sigma_r, "n": n,
                                    "cc": grand, "clcl": grand - A2 * rbar,
                                    "cucl": grand + A2 * rbar,
                                    "cout": cout})
            else:
                cout = float(((xbar < grand - A3 * sbar)
                              | (xbar > grand + A3 * sbar)).sum())
                tbl, info = finish(kind, sd, sbar, B3 * sbar, B4 * sbar,
                                   {"sigma": sigma_s, "n": n,
                                    "cc": grand, "clcl": grand - A3 * sbar,
                                    "cucl": grand + A3 * sbar,
                                    "cout": cout})
            return multi_out(it, [tbl, info])

        # Attribute charts: data is a count vector.
        if min(data.shape) != 1:
            raise EvalError("spccharts: شمارش‌ها بردارند")
        d = data.ravel()
        if np.any(d < 0) or np.any(np.abs(d - np.round(d)) > 1e-9):
            raise EvalError("spccharts: شمارش‌ها صحیح نامنفی‌اند")
        if kind == "c":
            if len(a) == 3:
                raise EvalError(
                    "spccharts: نمودار c فرصت ثابت دارد و ورودی سوم "
                    "نمی‌خواهد؛ برای فرصت متغیر 'u' را به کار ببر")
            cbar = d.mean()
            half = 3.0 * math.sqrt(cbar)
            tbl, info = finish(kind, d, cbar, max(0.0, cbar - half),
                               cbar + half, {})
            return multi_out(it, [tbl, info])
        if len(a) != 3:
            raise EvalError(
                f"spccharts: نمودار {kind} اندازهٔ نمونه n می‌خواهد: "
                f"spccharts(d, '{kind}', n)")
        nmat = mat(a[2], "n")
        if min(nmat.shape) != 1:
            raise EvalError("spccharts: n اسکالر یا بردار است")
        nvec = nmat.ravel()
        if nvec.size == 1:
            nvec = np.full(d.shape, nvec[0])
        if nvec.size != d.size:
            raise EvalError(
                "spccharts: n اسکالر یا هم‌اندازهٔ شمارش‌هاست")
        if np.any(nvec <= 0) or np.any(
                np.abs(nvec - np.round(nvec)) > 1e-9):
            raise EvalError("spccharts: n صحیح مثبت است")
        if kind in ("p", "np") and np.any(d > nvec):
            raise EvalError(
                "spccharts: شمار معیوب از اندازهٔ نمونه بیشتر نمی‌شود")
        if kind == "p":
            pbar = d.sum() / nvec.sum()
            stat = d / nvec
            half = 3.0 * np.sqrt(pbar * (1 - pbar) / nvec)
            tbl, info = finish(kind, stat, pbar,
                               np.maximum(0.0, pbar - half),
                               np.minimum(1.0, pbar + half),
                               {"n": float(nvec[0])
                                if np.all(nvec == nvec[0])
                                else float("nan")})
        elif kind == "np":
            if not np.all(nvec == nvec[0]):
                raise EvalError(
                    "spccharts: نمودار np اندازهٔ نمونهٔ ثابت می‌خواهد؛ "
                    "برای n متغیر 'p' را به کار ببر")
            n0 = nvec[0]
            pbar = d.sum() / (n0 * d.size)
            center = n0 * pbar
            half = 3.0 * math.sqrt(n0 * pbar * (1 - pbar))
            tbl, info = finish(kind, d, center,
                               max(0.0, center - half),
                               min(n0, center + half), {"n": n0})
        else:  # u
            ubar = d.sum() / nvec.sum()
            stat = d / nvec
            half = 3.0 * np.sqrt(ubar / nvec)
            tbl, info = finish(kind, stat, ubar,
                               np.maximum(0.0, ubar - half), ubar + half,
                               {"n": float(nvec[0])
                                if np.all(nvec == nvec[0])
                                else float("nan")})
        return multi_out(it, [tbl, info])

    return {"spccharts": (
        spccharts,
        "[tbl, info] = spccharts(data, type, n)\n"
        "نمودارهای کنترل شوهارت در یک درگاه: type یکی از 'xbar' و 'r' و "
        "'s' (data ماتریس زیرگروه‌ها، هر سطر یک زیرگروه با اندازهٔ 2 تا "
        "25؛ ثابت‌های A2 و D3 و D4 و A3 و B3 و B4 جدولی) و 'p' و 'np' "
        "(شمار معیوب d و اندازهٔ نمونه n اسکالر یا برداری؛ np فقط n ثابت) "
        "و 'c' (شمار نقص با فرصت ثابت) و 'u' (نقص در هر واحد) است. "
        "ستون‌های tbl برابر [stat CL LCL UCL out] و info مرکز، "
        "sigmaWithin برآوردی (Rbar/d2 یا Sbar/c4)، شمار بیرون‌افتاده و "
        "حدود نمودار همراه (R یا S برای xbar و برعکس) را دارد. حدود "
        "وصفی به [0,1] یا [0,n] بریده می‌شوند.\n"
        "مثال: [tbl, info] = spccharts([10 11 9 10; 12 11 10 11; "
        "9 10 11 10], 'xbar')",
        (-1, 2), "جعبه‌ابزار مهندسی صنایع")}
