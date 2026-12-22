"""Phase 573: pivot_table -- pivot table with margins, as a table.

pivot (core) returns a bare matrix.  pivot_table returns a named
table: first column holds row labels, one column per column-label,
and optional Total row/column whose margins are aggregated from the
raw observations (never averaged from cells, so a mean margin is the
true grand mean).  Methods include median/std/first/last beyond the
core set; empty cells take 'FillValue' (NaN, or 0 for count).
"""
import math
import re


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]
    TableArray = H["TableArray"]
    CellArray = H["CellArray"]
    StringArray = H["StringArray"]
    StructArray = H["StructArray"]
    CAT = "جدول"
    METHODS = ("mean", "sum", "count", "min", "max", "median", "std",
               "var", "first", "last", "range")

    def num(x):
        return np.array([[float(x)]])

    def labels(v, n, what):
        """-> (list of label or None, kind)"""
        if isinstance(v, (CellArray, StringArray)) or \
                hasattr(v, "cats"):
            items = v.flat_column_major()
            if len(items) != n:
                raise EvalError(f"pivot_table: شمار {what} با vals "
                                "نمی‌خواند")
            out = []
            for x in items:
                t = x if isinstance(x, str) else H["text_of"](x)
                out.append(t)
            return out, "text"
        G = np.asarray(H["as_array"](v), dtype=float)
        if np.iscomplexobj(G):
            raise EvalError(f"pivot_table: {what} حقیقی است")
        flat = G.ravel(order="F")
        if flat.size != n:
            raise EvalError(f"pivot_table: شمار {what} با vals "
                            "نمی‌خواند")
        return [None if math.isnan(x) else float(x) for x in flat], "num"

    def agg(method, vals, fill):
        vals = [v for v in vals if math.isfinite(v)]
        if method == "count":
            return float(len(vals))
        if not vals:
            return fill
        arr = np.array(vals)
        if method == "mean":
            return float(arr.mean())
        if method == "sum":
            return float(arr.sum())
        if method == "min":
            return float(arr.min())
        if method == "max":
            return float(arr.max())
        if method == "median":
            return float(np.median(arr))
        if method == "std":
            return float(arr.std(ddof=1)) if len(arr) > 1 else 0.0
        if method == "var":
            return float(arr.var(ddof=1)) if len(arr) > 1 else 0.0
        if method == "first":
            return vals[0]
        if method == "last":
            return vals[-1]
        return float(arr.max() - arr.min())          # range

    def col_name(label, used):
        if isinstance(label, float):
            base = "C_" + ("%g" % label)
        else:
            base = str(label)
        base = re.sub(r"[^A-Za-z0-9_]", "_", base)
        if not base or not base[0].isalpha():
            base = "C_" + base
        name, k = base, 2
        while name in used:
            name = f"{base}_{k}"
            k += 1
        used.add(name)
        return name

    def pivot_table(it, a):
        if len(a) < 3:
            raise EvalError("pivot_table: [T, info] = pivot_table(rows, "
                            "cols, vals, 'Method', 'mean')")
        vals_arr = np.asarray(H["as_array"](a[2]), dtype=float)
        if np.iscomplexobj(vals_arr):
            raise EvalError("pivot_table: vals حقیقی است")
        vals = [float(v) for v in vals_arr.ravel(order="F")]
        n = len(vals)
        if n == 0:
            raise EvalError("pivot_table: vals خالی است")
        opts = H["name_value"]("pivot_table", list(a[3:]),
                               ["Method", "Margins", "FillValue",
                                "RowName"])
        method = "mean"
        if "Method" in opts:
            t = H["text_of"](opts["Method"])
            if t is None or t.strip().lower() not in METHODS:
                raise EvalError("pivot_table: Method یکی از " +
                                " و ".join(METHODS) + " است")
            method = t.strip().lower()
        margins = False
        if "Margins" in opts:
            try:
                margins = bool(H["scalar"](opts["Margins"]))
            except EvalError:
                raise EvalError("pivot_table: Margins منطقی است") \
                    from None
        fill = 0.0 if method == "count" else np.nan
        if "FillValue" in opts:
            try:
                fill = float(H["scalar"](opts["FillValue"]))
            except EvalError:
                raise EvalError("pivot_table: FillValue عدد اسکالر است") \
                    from None
        row_name = "Row"
        if "RowName" in opts:
            t = H["text_of"](opts["RowName"])
            if t is None or not re.match(r"^[A-Za-z]\w*$", t):
                raise EvalError("pivot_table: RowName نام معتبر ستون است")
            row_name = t
        rlab, rkind = labels(a[0], n, "rows")
        clab, ckind = labels(a[1], n, "cols")
        r_uniq = sorted({x for x in rlab if x is not None})
        c_uniq = sorted({x for x in clab if x is not None})
        if not r_uniq or not c_uniq:
            raise EvalError("pivot_table: برچسب سطر یا ستون همه گمشده‌اند")
        if len(r_uniq) * len(c_uniq) > 100000:
            raise EvalError("pivot_table: جدول از 100000 خانه می‌گذرد")
        cells = {(r, c): [] for r in r_uniq for c in c_uniq}
        row_all = {r: [] for r in r_uniq}
        col_all = {c: [] for c in c_uniq}
        dropped = 0
        for r, c, v in zip(rlab, clab, vals):
            if r is None or c is None:
                dropped += 1
                continue
            cells[(r, c)].append(v)
            row_all[r].append(v)
            col_all[c].append(v)
        used = {row_name}
        names = [row_name] + [col_name(c, used) for c in c_uniq]
        if margins:
            names.append(col_name("Total", used))
        body = []
        for r in r_uniq:
            row = [agg(method, cells[(r, c)], fill) for c in c_uniq]
            if margins:
                row.append(agg(method, row_all[r], fill))
            body.append(row)
        if margins:
            total_row = [agg(method, col_all[c], fill) for c in c_uniq]
            total_row.append(agg(method, [v for r in r_uniq
                                          for v in row_all[r]], fill))
            body.append(total_row)
        cols = []
        if rkind == "text":
            lab = list(r_uniq) + (["Total"] if margins else [])
            cols.append(StringArray([[x] for x in lab]))
        else:
            lab = list(r_uniq) + ([np.nan] if margins else [])
            cols.append(np.array([[x] for x in lab], dtype=float))
        body_arr = np.array(body, dtype=float)
        for j in range(body_arr.shape[1]):
            cols.append(body_arr[:, [j]])
        T = TableArray(names, cols)
        counts = np.array([[float(len([v for v in cells[(r, c)]
                                        if math.isfinite(v)]))
                            for c in c_uniq] for r in r_uniq])
        fields = ["method", "rowLabels", "colLabels", "counts",
                  "droppedMissing", "grand"]
        row = {"method": method,
               "rowLabels": CellArray([[x] for x in r_uniq]),
               "colLabels": CellArray([[x] for x in c_uniq]),
               "counts": counts, "droppedMissing": num(dropped),
               "grand": num(agg(method, [v for r in r_uniq
                                         for v in row_all[r]], fill))}
        return H["multi_out"](it, [T, StructArray(fields, [[row]])])

    return {"pivot_table": (
        pivot_table,
        "[T, info] = pivot_table(rows, cols, vals, 'Method', 'mean', "
        "'Margins', true)\n"
        "جدول محوری نام‌دار: ستون نخست برچسب سطرها و هر ستون دیگر یک "
        "برچسب ستونی است؛ Method از mean و sum و count و min و max و "
        "median و std و var و first و last و range. حاشیهٔ Total از "
        "دادهٔ خام تجمیع می‌شود، نه از میانگین خانه‌ها، و خانهٔ خالی "
        "FillValue (پیش‌فرض NaN و در count صفر) می‌گیرد.\n"
        "مثال: [T, info] = pivot_table({'a';'a';'b';'b'}, "
        "{'x';'y';'x';'y'}, [1;2;3;4], 'Method', 'sum', 'Margins', true)",
        (-1, 2), CAT)}
