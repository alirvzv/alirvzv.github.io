"""Phase 574: timetable2 -- build/regularize a timetable.

timetable/retime (core) build and resample.  timetable2 additionally
sorts row times, merges duplicate timestamps (mean/first/last/sum),
regularizes onto a fixed step either by interpolation
(linear/previous/next/nearest/fillmissing) or by bin aggregation
(mean/sum/min/max/count over [t, t+step) bins), and reports gap and
regularity diagnostics.  Input is (times, X) or an existing
timetable; datetime/duration row times keep their type.
"""
import math


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]
    TableArray = H["TableArray"]
    CellArray = H["CellArray"]
    StringArray = H["StringArray"]
    StructArray = H["StructArray"]
    CAT = "تاریخ و زمان"
    INTERP = ("linear", "previous", "next", "nearest", "fillmissing")
    AGG = ("mean", "sum", "min", "max", "count")
    DUP = ("mean", "first", "last", "sum")

    def num(x):
        return np.array([[float(x)]])

    def times_of(v):
        """-> (list of float times, prototype grid or None)"""
        if hasattr(v, "flat_column_major") and not isinstance(
                v, (CellArray, StringArray, StructArray)):
            flat = v.flat_column_major()
            if any(not isinstance(x, (int, float)) or
                   (isinstance(x, float) and math.isnan(x))
                   for x in flat):
                raise EvalError("timetable2: زمان سطر گمشده (NaT) "
                                "نمی‌شود")
            return [float(x) for x in flat], v
        G = np.asarray(H["as_array"](v), dtype=float)
        flat = [float(x) for x in G.ravel(order="F")]
        if any(math.isnan(x) for x in flat):
            raise EvalError("timetable2: زمان NaN نمی‌شود")
        return flat, None

    def interp_col(t, y, tq, method):
        out = []
        for q in tq:
            if q < t[0] - 1e-9 or q > t[-1] + 1e-9:
                out.append(np.nan)
                continue
            # locate segment
            import bisect
            j = bisect.bisect_left(t, q - 1e-12)
            if j < len(t) and abs(t[j] - q) <= 1e-9:
                out.append(y[j])
            elif method == "fillmissing":
                out.append(np.nan)
            elif method == "previous":
                out.append(y[j - 1] if j > 0 else np.nan)
            elif method == "next":
                out.append(y[j] if j < len(t) else np.nan)
            elif method == "nearest":
                if j == 0:
                    out.append(y[0])
                elif j >= len(t):
                    out.append(y[-1])
                else:
                    out.append(y[j - 1] if q - t[j - 1] <= t[j] - q
                               else y[j])
            else:                                    # linear
                if j == 0 or j >= len(t):
                    out.append(np.nan)
                else:
                    w = (q - t[j - 1]) / (t[j] - t[j - 1])
                    out.append(y[j - 1] * (1 - w) + y[j] * w)
        return out

    def agg_col(t, y, grid, step, method):
        out = []
        for k, g in enumerate(grid):
            hi = g + step
            vals = [y[i] for i in range(len(t))
                    if g - 1e-9 <= t[i] < hi - 1e-9 or
                    (k == len(grid) - 1 and abs(t[i] - hi) <= 1e-9)]
            vals = [v for v in vals if math.isfinite(v)]
            if method == "count":
                out.append(float(len(vals)))
            elif not vals:
                out.append(np.nan)
            elif method == "mean":
                out.append(float(np.mean(vals)))
            elif method == "sum":
                out.append(float(np.sum(vals)))
            elif method == "min":
                out.append(float(np.min(vals)))
            else:
                out.append(float(np.max(vals)))
        return out

    def timetable2(it, a):
        if not a:
            raise EvalError("timetable2: [TT, info] = timetable2(times, "
                            "X, 'TimeStep', 1, 'Method', 'linear')")
        proto = None
        extra_cols = None
        if isinstance(a[0], TableArray):
            TT = a[0]
            if not TT.is_timetable:
                raise EvalError("timetable2: ورودی جدول زمانی "
                                "(timetable) باشد")
            times, proto = times_of(TT.rowtimes)
            names = list(TT.names)
            numeric = []
            extra_cols = []
            for nm, col in zip(TT.names, TT.cols):
                if isinstance(col, np.ndarray):
                    numeric.append((nm, np.asarray(col, dtype=float)))
                else:
                    extra_cols.append((nm, col))
            rest = list(a[1:])
        else:
            if len(a) < 2:
                raise EvalError("timetable2: times و X هر دو لازم‌اند")
            times, proto = times_of(a[0])
            X = np.asarray(H["as_array"](a[1]), dtype=float)
            if np.iscomplexobj(X):
                raise EvalError("timetable2: X حقیقی است")
            if X.ndim == 1:
                X = X.reshape(-1, 1)
            if X.shape[0] == 1 and X.shape[1] == len(times) \
                    and len(times) > 1:
                X = X.T
            if X.shape[0] != len(times):
                raise EvalError("timetable2: سطرهای X با شمار زمان‌ها "
                                "نمی‌خواند")
            numeric = [(f"Var{k + 1}", X[:, [k]])
                       for k in range(X.shape[1])]
            names = [nm for nm, _ in numeric]
            rest = list(a[2:])
        if not times:
            raise EvalError("timetable2: زمانی نیست")
        opts = H["name_value"]("timetable2", rest,
                               ["VariableNames", "TimeStep", "Method",
                                "DuplicateMethod"])
        if "VariableNames" in opts:
            v = opts["VariableNames"]
            if isinstance(v, (CellArray, StringArray)):
                items = [x if isinstance(x, str) else H["text_of"](x)
                         for x in v.flat_column_major()]
            elif H["text_of"](v) is not None:
                items = [H["text_of"](v)]
            else:
                items = None
            if not items or len(items) != len(numeric) or \
                    any(x is None for x in items):
                raise EvalError("timetable2: VariableNames به شمار "
                                "ستون‌های عددی نام می‌خواهد")
            numeric = [(items[k], numeric[k][1])
                       for k in range(len(numeric))]
            names = items + [nm for nm, _ in (extra_cols or [])]
        method = "linear"
        if "Method" in opts:
            t = H["text_of"](opts["Method"])
            if t is None or t.strip().lower() not in INTERP + AGG:
                raise EvalError("timetable2: Method یکی از " +
                                " و ".join(INTERP + AGG) + " است")
            method = t.strip().lower()
        dup = "mean"
        if "DuplicateMethod" in opts:
            t = H["text_of"](opts["DuplicateMethod"])
            if t is None or t.strip().lower() not in DUP:
                raise EvalError("timetable2: DuplicateMethod یکی از " +
                                " و ".join(DUP) + " است")
            dup = t.strip().lower()
        step = None
        if "TimeStep" in opts:
            sv = opts["TimeStep"]
            if hasattr(sv, "flat_column_major"):
                flat = sv.flat_column_major()
                if len(flat) != 1 or not isinstance(flat[0],
                                                    (int, float)):
                    raise EvalError("timetable2: TimeStep اسکالر است")
                step = float(flat[0])
            else:
                try:
                    step = float(H["scalar"](sv))
                except EvalError:
                    raise EvalError("timetable2: TimeStep عدد روز یا "
                                    "duration اسکالر است") from None
            if not math.isfinite(step) or step <= 0:
                raise EvalError("timetable2: TimeStep مثبت است")
        if method in AGG and step is None:
            raise EvalError("timetable2: روش تجمیعی TimeStep می‌خواهد")
        if extra_cols and method not in ("previous", "next",
                                         "nearest", "fillmissing"):
            raise EvalError("timetable2: ستون غیرعددی با روش "
                            "previous/next/nearest/fillmissing می‌آید")
        # sort + merge duplicates (numeric mean/first/last/sum;
        # extra columns take the first/last row of the group)
        order = sorted(range(len(times)), key=lambda i: times[i])
        groups = []
        for i in order:
            if groups and abs(times[i] - groups[-1][0]) <= 1e-9:
                groups[-1][1].append(i)
            else:
                groups.append((times[i], [i]))
        t_sorted = [g[0] for g in groups]
        merged = len(times) - len(groups)
        cols_data = {}
        for nm, col in numeric:
            vals = []
            for _, idx in groups:
                colvals = [col[i] for i in idx]      # row arrays
                if dup == "first":
                    vals.append(colvals[0])
                elif dup == "last":
                    vals.append(colvals[-1])
                elif dup == "sum":
                    vals.append(np.nansum(np.array(colvals), axis=0))
                else:
                    vals.append(np.nanmean(np.array(colvals), axis=0))
            cols_data[nm] = np.array(vals, dtype=float) \
                if vals else np.zeros((0, col.shape[1]))
        extra_rows = {}
        for nm, col in (extra_cols or []):
            extra_rows[nm] = [list(col.data[idx[-1] if dup == "last"
                                            else idx[0]])
                              for _, idx in groups]
        diffs = np.diff(t_sorted) if len(t_sorted) > 1 else np.array([])
        is_regular = bool(len(diffs) and
                          np.allclose(diffs, diffs[0], rtol=1e-9,
                                      atol=1e-9))
        # build output grid
        if step is not None:
            span = t_sorted[-1] - t_sorted[0]
            k_max = int(math.floor(span / step + 1e-9))
            if k_max > 200000:
                raise EvalError("timetable2: شبکهٔ زمانی از 200000 "
                                "نقطه می‌گذرد")
            grid = [t_sorted[0] + k * step for k in range(k_max + 1)]
            if method in AGG and grid and \
                    t_sorted[-1] > grid[-1] + 1e-9:
                grid.append(grid[-1] + step)
        else:
            grid = list(t_sorted)
        out_cols, out_names = [], []
        for nm, _ in numeric:
            data = cols_data[nm]
            sub = []
            for c in range(data.shape[1]):
                y = [float(v) for v in data[:, c]]
                if step is None:
                    sub.append(y)
                elif method in AGG:
                    sub.append(agg_col(t_sorted, y, grid, step, method))
                else:
                    sub.append(interp_col(t_sorted, y, grid, method))
            out_names.append(nm)
            out_cols.append(np.array(sub, dtype=float).T
                            if sub else np.zeros((len(grid), 0)))
        for nm, col in (extra_cols or []):
            rows = extra_rows[nm]
            if step is None:
                picked = rows
            else:
                picked = []
                for q in grid:
                    import bisect
                    j = bisect.bisect_left(t_sorted, q - 1e-12)
                    exact = j < len(t_sorted) and \
                        abs(t_sorted[j] - q) <= 1e-9
                    if exact:
                        picked.append(rows[j])
                    elif method == "fillmissing":
                        w = len(rows[0]) if rows else 1
                        picked.append([None] * w)
                    elif method == "previous":
                        picked.append(rows[j - 1] if j > 0
                                      else [None] * len(rows[0]))
                    elif method == "next":
                        picked.append(rows[j] if j < len(rows)
                                      else [None] * len(rows[0]))
                    else:                            # nearest
                        if j == 0:
                            picked.append(rows[0])
                        elif j >= len(rows):
                            picked.append(rows[-1])
                        else:
                            picked.append(
                                rows[j - 1]
                                if q - t_sorted[j - 1] <= t_sorted[j] - q
                                else rows[j])
            out_names.append(nm)
            out_cols.append(col._spawn([list(r) for r in picked])
                            if hasattr(col, "_spawn")
                            else type(col)([list(r) for r in picked]))
        if proto is not None:
            rowtimes = proto._spawn([[t] for t in grid])
            TT = TableArray(out_names, out_cols, None, rowtimes, "Time")
        else:
            TT = TableArray(["Time"] + out_names,
                            [np.array([[t] for t in grid])] + out_cols)
        ref_step = step if step is not None else (
            float(np.median(diffs)) if len(diffs) else np.nan)
        missing_steps = 0
        if ref_step and math.isfinite(ref_step) and len(diffs):
            missing_steps = int(sum(max(0, round(d / ref_step) - 1)
                                    for d in diffs))
        fields = ["rowsIn", "rowsOut", "duplicatesMerged", "isRegular",
                  "stepDays", "maxGapDays", "missingSteps", "startTime",
                  "endTime", "method"]
        row = {"rowsIn": num(len(times)), "rowsOut": num(len(grid)),
               "duplicatesMerged": num(merged),
               "isRegular": H["logical_scalar"](is_regular),
               "stepDays": num(ref_step),
               "maxGapDays": num(float(diffs.max()) if len(diffs)
                                 else 0.0),
               "missingSteps": num(missing_steps),
               "startTime": num(t_sorted[0]),
               "endTime": num(t_sorted[-1]), "method": method}
        return H["multi_out"](it, [TT, StructArray(fields, [[row]])])

    return {"timetable2": (
        timetable2,
        "[TT, info] = timetable2(times, X, 'TimeStep', 1, 'Method', "
        "'linear')\n"
        "جدول زمانی پیشرفته: زمان‌ها مرتب و تکراری‌ها با "
        "DuplicateMethod (mean و first و last و sum) ادغام می‌شوند؛ با "
        "TimeStep (روز) شبکهٔ منظم ساخته می‌شود و Method یا درون‌یابی "
        "است (linear و previous و next و nearest و fillmissing) یا "
        "تجمیع سطلی روی بازه‌های [t, t+step) (mean و sum و min و max و "
        "count). ورودی می‌تواند timetable آماده هم باشد و info نظم، "
        "بزرگ‌ترین شکاف و گام‌های گمشده را گزارش می‌کند.\n"
        "مثال: t = datetime(2026,1,1) + days([0;2;2;4]); "
        "[TT, info] = timetable2(t, [0;20;40;80], 'TimeStep', 1)",
        (-1, 2), CAT)}
