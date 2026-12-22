"""Phase 366: innerjoin/outerjoin for tables.

innerjoin(T1, T2) joins on the common variables; 'Keys', 'id' (or a
cell of names) picks key variables explicitly. outerjoin keeps
unmatched rows, filling numeric columns with NaN and text columns
with ''. Non-key name clashes get _T1/_T2 suffixes. Row order:
left rows in order (each with its right matches in order), then for
outerjoin the unmatched right rows.
"""
import math


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]
    TableArray = H["TableArray"]
    CellArray = H["CellArray"]
    StringArray = H["StringArray"]

    def table(a, name, what):
        if not isinstance(a, TableArray):
            raise EvalError(f"{name}: {what} باید جدول (table) باشد")
        return a

    def height(T):
        if not T.cols:
            return 0
        c = T.cols[0]
        return c.shape[0] if hasattr(c, "shape") else len(c.data)

    def col_rows(col, n):
        """Column as list of per-row values (scalar or 1xk array)."""
        if isinstance(col, np.ndarray):
            if col.ndim == 1:
                col = col.reshape(-1, 1)
            return [col[i] for i in range(n)], "num"
        if isinstance(col, StringArray):
            return [col.data[i][0] if col.data[i] else None
                    for i in range(n)], "str"
        if isinstance(col, CellArray):
            return [col.data[i][0] if col.data[i] else None
                    for i in range(n)], "cell"
        raise EvalError("innerjoin/outerjoin: ستون جدول از نوع "
                        "پشتیبانی‌نشده است")

    def build_col(rows, kind):
        if kind == "num":
            width = max((len(r) for r in rows if r is not None),
                        default=1)
            out = np.full((len(rows), width), np.nan)
            for i, r in enumerate(rows):
                if r is not None:
                    out[i, :len(r)] = r
            return out
        if kind == "str":
            return StringArray([[r if r is not None else ""]
                                 for r in rows])
        return CellArray([[r] for r in rows])

    def key_tuple(T, keys, i, cache):
        vals = []
        for k in keys:
            rows, _ = cache[k]
            v = rows[i]
            if isinstance(v, np.ndarray):
                if v.size != 1:
                    raise EvalError("innerjoin/outerjoin: ستون کلید باید "
                                    "اسکالر در هر سطر باشد")
                v = float(v.ravel()[0])
                if math.isnan(v):
                    v = ("NaN",)  # NaN keys match each other here
            vals.append(v)
        return tuple(vals)

    def join(it, a, outer):
        name = "outerjoin" if outer else "innerjoin"
        if len(a) not in (2, 4):
            raise EvalError(f"{name} دو یا چهار ورودی می‌خواهد: "
                            f"T = {name}(T1, T2, 'Keys', 'id')")
        T1 = table(a[0], name, "T1")
        T2 = table(a[1], name, "T2")
        if len(a) == 4:
            opt = H["text_of"](a[2])
            if opt is None or opt.strip().lower() != "keys":
                raise EvalError(f"{name}: تنها گزینه 'Keys' است")
            kv = a[3]
            t = H["text_of"](kv)
            if t is not None:
                keys = [t]
            elif isinstance(kv, CellArray):
                keys = [H["text_of"](c) for row in kv.data for c in row]
                if any(k is None for k in keys) or not keys:
                    raise EvalError(f"{name}: 'Keys' نام ستون یا سلول "
                                    "نام‌هاست")
            else:
                raise EvalError(f"{name}: 'Keys' نام ستون یا سلول نام‌هاست")
        else:
            keys = [n for n in T1.names if n in T2.names]
            if not keys:
                raise EvalError(f"{name}: ستون مشترکی برای کلید نیست؛ "
                                "'Keys' را صریح بدهید")
        for k in keys:
            if k not in T1.names or k not in T2.names:
                raise EvalError(f"{name}: ستون کلید '{k}' در هر دو جدول "
                                "نیست")
        n1, n2 = height(T1), height(T2)
        cache1 = {n: col_rows(T1.cols[T1.names.index(n)], n1)
                  for n in T1.names}
        cache2 = {n: col_rows(T2.cols[T2.names.index(n)], n2)
                  for n in T2.names}
        right = {}
        for j in range(n2):
            right.setdefault(key_tuple(T2, keys, j, cache2), []).append(j)
        pairs, matched_right = [], set()
        for i in range(n1):
            js = right.get(key_tuple(T1, keys, i, cache1), [])
            if js:
                for j in js:
                    pairs.append((i, j))
                    matched_right.add(j)
            elif outer:
                pairs.append((i, None))
        if outer:
            for j in range(n2):
                if j not in matched_right:
                    pairs.append((None, j))
        # output columns: keys once, then left extras, then right extras
        left_extra = [n for n in T1.names if n not in keys]
        right_extra = [n for n in T2.names if n not in keys]
        clash = set(left_extra) & set(right_extra)
        out_names, out_cols = [], []
        for k in keys:
            rows1, kind = cache1[k]
            rows2, _ = cache2[k]
            out_names.append(k)
            out_cols.append(build_col(
                [rows1[i] if i is not None else rows2[j]
                 for i, j in pairs], kind))
        for n in left_extra:
            rows, kind = cache1[n]
            out_names.append(n + "_T1" if n in clash else n)
            out_cols.append(build_col(
                [rows[i] if i is not None else None for i, j in pairs],
                kind))
        for n in right_extra:
            rows, kind = cache2[n]
            out_names.append(n + "_T2" if n in clash else n)
            out_cols.append(build_col(
                [rows[j] if j is not None else None for i, j in pairs],
                kind))
        return TableArray(out_names, out_cols)

    cat = "فایل و زمان"
    note = ("کلید پیش‌فرض ستون‌های مشترک است و با 'Keys' صریح می‌شود؛ "
            "ستون هم‌نام غیرکلید پسوند _T1 و _T2 می‌گیرد.")
    return {
        "innerjoin": (lambda it, a: join(it, a, False),
                      "T = innerjoin(T1, T2, 'Keys', 'id')\n"
                      "پیوند درونی دو جدول: تنها سطرهایی که کلیدشان در هر "
                      "دو جدول هست، به ترتیب سطرهای T1. " + note + "\n"
                      "مثال: T = innerjoin(table([1;2],'VariableNames',{'id'}),"
                      " table([2;3],'VariableNames',{'id'}))",
                      (-1, 1), cat),
        "outerjoin": (lambda it, a: join(it, a, True),
                      "T = outerjoin(T1, T2, 'Keys', 'id')\n"
                      "پیوند بیرونی دو جدول: همهٔ سطرها می‌مانند و جای خالی "
                      "ستون عددی NaN و ستون متنی رشتهٔ تهی است. " + note
                      + "\n"
                      "مثال: T = outerjoin(table([1;2],'VariableNames',{'id'}),"
                      " table([2;3],'VariableNames',{'id'}))",
                      (-1, 1), cat),
    }
