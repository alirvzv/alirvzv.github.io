"""Phase 572: groupsummary2 -- advanced group summary as a table.

groupsummary (phase 194) computes one statistic.  groupsummary2
computes several at once (including quartiles, IQR, SEM, CV and
skewness), over numeric multi-key or text/categorical groups, and
returns a table whose columns are named V<k>_<method>, plus a report.
NaN values are omitted per statistic; missing group labels are
dropped unless 'IncludeMissing' is true, when they form a last group.
"""
import math


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]
    TableArray = H["TableArray"]
    CellArray = H["CellArray"]
    StringArray = H["StringArray"]
    StructArray = H["StructArray"]
    CAT = "آمار و احتمال"
    METHODS = ("mean", "sum", "min", "max", "median", "std", "var",
               "count", "range", "q1", "q3", "iqr", "p90", "sem",
               "cv", "skew", "first", "last")

    def num(x):
        return np.array([[float(x)]])

    def stat(name, col):
        col = col[np.isfinite(col)]
        if col.size == 0:
            return np.nan
        if name == "mean":
            return col.mean()
        if name == "sum":
            return col.sum()
        if name == "min":
            return col.min()
        if name == "max":
            return col.max()
        if name == "median":
            return np.median(col)
        if name == "std":
            return col.std(ddof=1) if col.size > 1 else 0.0
        if name == "var":
            return col.var(ddof=1) if col.size > 1 else 0.0
        if name == "count":
            return float(col.size)
        if name == "range":
            return col.max() - col.min()
        if name == "q1":
            return np.percentile(col, 25)
        if name == "q3":
            return np.percentile(col, 75)
        if name == "iqr":
            return np.percentile(col, 75) - np.percentile(col, 25)
        if name == "p90":
            return np.percentile(col, 90)
        if name == "sem":
            return (col.std(ddof=1) / math.sqrt(col.size)
                    if col.size > 1 else 0.0)
        if name == "cv":
            m = col.mean()
            return (col.std(ddof=1) / m
                    if col.size > 1 and m != 0 else np.nan)
        if name == "skew":
            if col.size < 3:
                return np.nan
            d = col - col.mean()
            m2 = (d ** 2).mean()
            return float((d ** 3).mean() / m2 ** 1.5) if m2 > 0 \
                else 0.0
        if name == "first":
            return col[0]
        return col[-1]                       # last

    def group_keys(g, n, include_missing):
        """-> (keys list with None for missing, kind, nkeycols)."""
        if isinstance(g, (CellArray, StringArray)) or \
                hasattr(g, "cats"):
            items = g.flat_column_major() \
                if hasattr(g, "flat_column_major") else []
            if len(items) != n:
                raise EvalError("groupsummary2: شمار برچسب گروه با "
                                "مشاهده‌ها نمی‌خواند")
            keys = []
            for v in items:
                t = v if isinstance(v, str) else H["text_of"](v)
                keys.append((t,) if t is not None else None)
            return keys, "text", 1
        t = H["text_of"](g)
        if t is not None:
            raise EvalError("groupsummary2: groups برچسب هر مشاهده است")
        G = np.asarray(H["as_array"](g), dtype=float)
        if np.iscomplexobj(G):
            raise EvalError("groupsummary2: groups حقیقی است")
        if G.ndim == 1:
            G = G.reshape(-1, 1)
        if G.shape[0] == 1 and G.shape[1] == n and n > 1:
            G = G.T
        if G.shape[0] != n:
            raise EvalError("groupsummary2: سطرهای groups با مشاهده‌ها "
                            "نمی‌خواند")
        keys = []
        for row in G:
            keys.append(None if np.isnan(row).any()
                        else tuple(float(v) for v in row))
        return keys, "num", G.shape[1]

    def groupsummary2(it, a):
        if len(a) < 2:
            raise EvalError("groupsummary2: [T, info] = "
                            "groupsummary2(groups, values, methods)")
        values = np.asarray(H["as_array"](a[1]), dtype=float)
        if np.iscomplexobj(values):
            raise EvalError("groupsummary2: values حقیقی است")
        if values.ndim == 1:
            values = values.reshape(-1, 1)
        if values.shape[0] == 1 and values.shape[1] > 1:
            # row of observations only if groups say so; groups decide
            g0 = a[0]
            glen = g0.size if hasattr(g0, "size") else 0
            if glen == values.shape[1]:
                values = values.T
        n, p = values.shape
        if n == 0:
            raise EvalError("groupsummary2: مشاهده‌ای نیست")
        rest = list(a[2:])
        methods = ["mean", "std", "count"]
        if rest and H["text_of"](rest[0]) is not None and \
                H["text_of"](rest[0]).strip().lower() in METHODS:
            methods = [H["text_of"](rest[0]).strip().lower()]
            rest = rest[1:]
        elif rest and isinstance(rest[0], (CellArray, StringArray)):
            items = rest[0].flat_column_major()
            methods = []
            for v in items:
                t = v if isinstance(v, str) else H["text_of"](v)
                if t is None or t.strip().lower() not in METHODS:
                    raise EvalError("groupsummary2: روش ناشناخته؛ روش‌ها: "
                                    + " و ".join(METHODS))
                methods.append(t.strip().lower())
            if not methods:
                raise EvalError("groupsummary2: دست‌کم یک روش بدهید")
            rest = rest[1:]
        opts = H["name_value"]("groupsummary2", rest,
                               ["IncludeMissing", "ValueNames"])
        include_missing = False
        if "IncludeMissing" in opts:
            try:
                include_missing = bool(H["scalar"](
                    opts["IncludeMissing"]))
            except EvalError:
                raise EvalError("groupsummary2: IncludeMissing منطقی "
                                "است") from None
        vnames = [f"V{k + 1}" for k in range(p)]
        if "ValueNames" in opts:
            v = opts["ValueNames"]
            if isinstance(v, (CellArray, StringArray)):
                items = [x if isinstance(x, str) else H["text_of"](x)
                         for x in v.flat_column_major()]
                if len(items) != p or any(x is None for x in items):
                    raise EvalError("groupsummary2: ValueNames به شمار "
                                    "ستون‌های values نام می‌خواهد")
                vnames = items
            elif H["text_of"](v) is not None and p == 1:
                vnames = [H["text_of"](v)]
            else:
                raise EvalError("groupsummary2: ValueNames سلول نام‌هاست")
        keys, kind, nkey = group_keys(a[0], n, include_missing)
        present = [k for k in keys if k is not None]
        uniq = sorted(set(present))
        if include_missing and len(present) < n:
            uniq = uniq + [None]
        if not uniq:
            raise EvalError("groupsummary2: گروهی نمانده است")
        rows_of = {k: [i for i in range(n) if keys[i] == k]
                   for k in uniq}
        names, cols = [], []
        if kind == "text":
            names.append("Group")
            cols.append(StringArray(
                [[k[0] if k is not None else None] for k in uniq]))
        else:
            for c in range(nkey):
                names.append("Group" if nkey == 1 else f"Group{c + 1}")
                cols.append(np.array(
                    [[k[c] if k is not None else np.nan]
                     for k in uniq], dtype=float))
        names.append("Count")
        cols.append(np.array([[float(len(rows_of[k]))] for k in uniq]))
        for vi in range(p):
            for m in methods:
                names.append(f"{vnames[vi]}_{m}")
                cols.append(np.array(
                    [[stat(m, values[rows_of[k], vi])]
                     for k in uniq], dtype=float))
        T = TableArray(names, cols)
        fields = ["groupCount", "observations", "droppedMissing",
                  "missingValues", "methods"]
        row = {"groupCount": num(len(uniq)), "observations": num(n),
               "droppedMissing": num(0 if include_missing
                                     else n - len(present)),
               "missingValues": num(int(np.isnan(values).sum())),
               "methods": CellArray([[m] for m in methods])}
        return H["multi_out"](it, [T, StructArray(fields, [[row]])])

    return {"groupsummary2": (
        groupsummary2,
        "[T, info] = groupsummary2(groups, values, methods)\n"
        "خلاصهٔ گروهی پیشرفته در جدول: چند آماره با هم (mean و sum و "
        "median و std و var و q1 و q3 و iqr و p90 و sem و cv و skew و "
        "count و range و first و last) روی گروه عددی چندکلیده یا متنی/"
        "رده‌ای؛ ستون‌ها V1_mean و مانند آن‌اند و NaN در هر آماره "
        "نادیده گرفته می‌شود. 'IncludeMissing', true برچسب گمشده را "
        "گروه آخر می‌کند و 'ValueNames' نام ستون‌ها را می‌دهد.\n"
        "مثال: [T, info] = groupsummary2([1;1;2;2], [10;20;30;50], "
        "{'mean','std','count'})",
        (-1, 2), CAT)}
