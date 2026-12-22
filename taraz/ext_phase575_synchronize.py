"""Phase 575: synchronize -- align two timetables on one time grid.

MATLAB's synchronize, absent from the core: two timetables (or two
(times, X) pairs) are resampled onto the union of their row times,
their intersection, or a regular grid over the overlap, by linear /
previous / next / nearest interpolation or fillwithmissing.  Values
outside a series' own span become missing; clashing variable names
take _1/_2 suffixes.
"""
import bisect
import math


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]
    TableArray = H["TableArray"]
    CellArray = H["CellArray"]
    StringArray = H["StringArray"]
    StructArray = H["StructArray"]
    CAT = "تاریخ و زمان"
    METHODS = ("linear", "previous", "next", "nearest",
               "fillwithmissing")

    def num(x):
        return np.array([[float(x)]])

    def times_of(v, what):
        if hasattr(v, "flat_column_major") and not isinstance(
                v, (CellArray, StringArray, StructArray)):
            flat = v.flat_column_major()
            if any(not isinstance(x, (int, float)) or
                   (isinstance(x, float) and math.isnan(x))
                   for x in flat):
                raise EvalError(f"synchronize: زمان {what} گمشده "
                                "نمی‌شود")
            return [float(x) for x in flat], v
        G = np.asarray(H["as_array"](v), dtype=float)
        flat = [float(x) for x in G.ravel(order="F")]
        if any(math.isnan(x) for x in flat):
            raise EvalError(f"synchronize: زمان {what} NaN نمی‌شود")
        return flat, None

    def series(a, idx, what):
        """-> (times, proto, [(name, col)], next_idx)"""
        v = a[idx]
        if isinstance(v, TableArray):
            if not v.is_timetable:
                raise EvalError(f"synchronize: {what} جدول زمانی باشد")
            times, proto = times_of(v.rowtimes, what)
            return times, proto, list(zip(v.names, v.cols)), idx + 1
        if idx + 1 >= len(a):
            raise EvalError("synchronize: هر سری یا timetable است یا "
                            "جفت (times, X)")
        times, proto = times_of(v, what)
        X = np.asarray(H["as_array"](a[idx + 1]), dtype=float)
        if np.iscomplexobj(X):
            raise EvalError("synchronize: X حقیقی است")
        if X.ndim == 1:
            X = X.reshape(-1, 1)
        if X.shape[0] == 1 and X.shape[1] == len(times) \
                and len(times) > 1:
            X = X.T
        if X.shape[0] != len(times):
            raise EvalError("synchronize: سطرهای X با زمان‌ها نمی‌خواند")
        cols = [(f"Var{k + 1}", X[:, [k]]) for k in range(X.shape[1])]
        return times, proto, cols, idx + 2

    def dedup_sort(times, cols):
        order = sorted(range(len(times)), key=lambda i: times[i])
        keep = []
        for i in order:
            if keep and abs(times[i] - times[keep[-1]]) <= 1e-9:
                keep[-1] = i                    # last duplicate wins
            else:
                keep.append(i)
        t = [times[i] for i in keep]
        out = []
        for nm, col in cols:
            if isinstance(col, np.ndarray):
                out.append((nm, np.asarray(col, dtype=float)[keep]))
            else:
                out.append((nm, col, [list(col.data[i]) for i in keep]))
        return t, out

    def interp(t, y, q, method):
        if q < t[0] - 1e-9 or q > t[-1] + 1e-9:
            return np.nan
        j = bisect.bisect_left(t, q - 1e-12)
        if j < len(t) and abs(t[j] - q) <= 1e-9:
            return y[j]
        if method == "fillwithmissing":
            return np.nan
        if method == "previous":
            return y[j - 1] if j > 0 else np.nan
        if method == "next":
            return y[j] if j < len(t) else np.nan
        if method == "nearest":
            if j == 0:
                return y[0]
            if j >= len(t):
                return y[-1]
            return y[j - 1] if q - t[j - 1] <= t[j] - q else y[j]
        if j == 0 or j >= len(t):
            return np.nan
        w = (q - t[j - 1]) / (t[j] - t[j - 1])
        return y[j - 1] * (1 - w) + y[j] * w

    def synchronize(it, a):
        if len(a) < 2:
            raise EvalError("synchronize دو سری می‌خواهد: "
                            "[TT, info] = synchronize(TT1, TT2, "
                            "'Method', 'linear')")
        t1, proto1, cols1, nxt = series(a, 0, "سری نخست")
        t2, proto2, cols2, nxt = series(a, nxt, "سری دوم")
        opts = H["name_value"]("synchronize", list(a[nxt:]),
                               ["Method", "Grid", "TimeStep"])
        method = "linear"
        if "Method" in opts:
            t = H["text_of"](opts["Method"])
            if t is None or t.strip().lower() not in METHODS:
                raise EvalError("synchronize: Method یکی از " +
                                " و ".join(METHODS) + " است")
            method = t.strip().lower()
        grid_kind = "union"
        if "Grid" in opts:
            t = H["text_of"](opts["Grid"])
            if t is None or t.strip().lower() not in (
                    "union", "intersection", "regular"):
                raise EvalError("synchronize: Grid یکی از union و "
                                "intersection و regular است")
            grid_kind = t.strip().lower()
        step = None
        if "TimeStep" in opts:
            sv = opts["TimeStep"]
            if hasattr(sv, "flat_column_major"):
                flat = sv.flat_column_major()
                if len(flat) != 1 or not isinstance(flat[0],
                                                    (int, float)):
                    raise EvalError("synchronize: TimeStep اسکالر است")
                step = float(flat[0])
            else:
                try:
                    step = float(H["scalar"](sv))
                except EvalError:
                    raise EvalError("synchronize: TimeStep عدد روز یا "
                                    "duration اسکالر است") from None
            if not math.isfinite(step) or step <= 0:
                raise EvalError("synchronize: TimeStep مثبت است")
            grid_kind = "regular"
        if grid_kind == "regular" and step is None:
            raise EvalError("synchronize: شبکهٔ regular گام TimeStep "
                            "می‌خواهد")
        if proto1 is not None and proto2 is not None and \
                type(proto1) is not type(proto2):
            raise EvalError("synchronize: زمان دو سری از یک نوع باشد "
                            "(هر دو datetime یا هر دو duration)")
        if not t1 or not t2:
            raise EvalError("synchronize: سری خالی نمی‌شود")
        t1, cols1 = dedup_sort(t1, cols1)
        t2, cols2 = dedup_sort(t2, cols2)
        if any(not isinstance(c[1], np.ndarray) for c in cols1 + cols2) \
                and method == "linear":
            raise EvalError("synchronize: ستون غیرعددی با linear "
                            "نمی‌آید؛ previous یا fillwithmissing")
        if grid_kind == "union":
            grid = sorted(set(t1) | set(t2))
        elif grid_kind == "intersection":
            s2 = set(t2)
            grid = [t for t in t1 if t in s2]
            if not grid:
                raise EvalError("synchronize: زمان مشترکی نیست")
        else:
            lo = max(t1[0], t2[0])
            hi = min(t1[-1], t2[-1])
            if hi < lo:
                raise EvalError("synchronize: بازهٔ مشترک دو سری خالی "
                                "است")
            k_max = int(math.floor((hi - lo) / step + 1e-9))
            if k_max > 200000:
                raise EvalError("synchronize: شبکه از 200000 نقطه "
                                "می‌گذرد")
            grid = [lo + k * step for k in range(k_max + 1)]
        names1 = [c[0] for c in cols1]
        names2 = [c[0] for c in cols2]
        clash = set(names1) & set(names2)
        out_names, out_cols = [], []
        for cols, t, suffix in ((cols1, t1, "_1"), (cols2, t2, "_2")):
            for entry in cols:
                nm = entry[0]
                out_names.append(nm + suffix if nm in clash else nm)
                if isinstance(entry[1], np.ndarray):
                    data = entry[1]
                    sub = [[interp(t, [float(v) for v in data[:, c]],
                                   q, method) for q in grid]
                           for c in range(data.shape[1])]
                    out_cols.append(np.array(sub, dtype=float).T)
                else:
                    col, rows = entry[1], entry[2]
                    picked = []
                    for q in grid:
                        j = bisect.bisect_left(t, q - 1e-12)
                        exact = j < len(t) and abs(t[j] - q) <= 1e-9
                        w = len(rows[0]) if rows else 1
                        if exact:
                            picked.append(rows[j])
                        elif method in ("fillwithmissing",) or \
                                q < t[0] or q > t[-1]:
                            picked.append([None] * w)
                        elif method == "previous":
                            picked.append(rows[j - 1] if j > 0
                                          else [None] * w)
                        elif method == "next":
                            picked.append(rows[j] if j < len(rows)
                                          else [None] * w)
                        else:
                            if j == 0:
                                picked.append(rows[0])
                            elif j >= len(rows):
                                picked.append(rows[-1])
                            else:
                                picked.append(
                                    rows[j - 1]
                                    if q - t[j - 1] <= t[j] - q
                                    else rows[j])
                    out_cols.append(col._spawn([list(r) for r in picked])
                                    if hasattr(col, "_spawn")
                                    else type(col)(
                                        [list(r) for r in picked]))
        proto = proto1 if proto1 is not None else proto2
        if proto is not None:
            TT = TableArray(out_names, out_cols, None,
                            proto._spawn([[t] for t in grid]), "Time")
        else:
            TT = TableArray(["Time"] + out_names,
                            [np.array([[t] for t in grid])] + out_cols)
        fields = ["rows", "grid", "method", "overlapStart",
                  "overlapEnd", "leftRows", "rightRows"]
        row = {"rows": num(len(grid)), "grid": grid_kind,
               "method": method,
               "overlapStart": num(max(t1[0], t2[0])),
               "overlapEnd": num(min(t1[-1], t2[-1])),
               "leftRows": num(len(t1)), "rightRows": num(len(t2))}
        return H["multi_out"](it, [TT, StructArray(fields, [[row]])])

    return {"synchronize": (
        synchronize,
        "[TT, info] = synchronize(TT1, TT2, 'Method', 'linear', 'Grid', "
        "'union')\n"
        "همگام‌سازی دو جدول زمانی روی شبکهٔ مشترک: Grid اجتماع زمان‌ها "
        "(union) یا اشتراک (intersection) یا شبکهٔ منظم روی بازهٔ مشترک "
        "با 'TimeStep' است و Method از linear و previous و next و "
        "nearest و fillwithmissing. بیرون از بازهٔ هر سری مقدار گمشده "
        "می‌نشیند و ستون هم‌نام پسوند _1 و _2 می‌گیرد. ورودی جفت "
        "(times, X) هم پذیرفته است.\n"
        "مثال: TT1 = timetable(datetime(2026,1,1) + days([0;2]), "
        "[0;20], 'VariableNames', {'a'}); TT2 = "
        "timetable(datetime(2026,1,1) + days([1;3]), [100;300], "
        "'VariableNames', {'b'}); [TT, info] = synchronize(TT1, TT2)",
        (-1, 2), CAT)}
