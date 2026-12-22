"""Phase 571: tablejoin -- complete table join.

innerjoin/outerjoin (phase 366) cover two join kinds on same-named
keys.  tablejoin adds left/right/full/semi/anti/cross joins,
differently-named left/right keys, and a match report.  Missing keys
(NaN, <missing>, <undefined>, NaT) never match, as in SQL.  Column
types are preserved (numeric, string, cell, datetime, duration,
categorical, struct) by spawning each output column from its source
column; unmatched cells of outer kinds take the type's missing value.
"""
import math


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]
    TableArray = H["TableArray"]
    CellArray = H["CellArray"]
    StringArray = H["StringArray"]
    StructArray = H["StructArray"]
    CAT = "جدول"
    TYPES = ("inner", "left", "right", "full", "semi", "anti", "cross")

    def num(x):
        return np.array([[float(x)]])

    def height(T):
        if T.cols:
            return T.cols[0].shape[0]
        return T.rowtimes.shape[0] if T.rowtimes is not None else 0

    def col_rows(col, n):
        """Per-row values: ndarray rows, or grid row lists."""
        if isinstance(col, np.ndarray):
            c = col.reshape(n, -1) if col.ndim == 2 else \
                col.reshape(n, 1)
            return [c[i] for i in range(n)], "num"
        if hasattr(col, "data"):
            return [list(col.data[i]) for i in range(n)], "grid"
        raise EvalError("tablejoin: ستون جدول از نوع پشتیبانی‌نشده است")

    def missing_row(col, kind):
        if kind == "num":
            w = col.shape[1] if col.ndim == 2 else 1
            return np.full(w, np.nan)
        width = len(col.data[0]) if col.data else 1
        if isinstance(col, StringArray):
            return [None] * width
        if isinstance(col, CellArray):
            return [H["empty_array"]() for _ in range(width)]
        if isinstance(col, StructArray):
            return [{} for _ in range(width)]
        # datetime/duration: NaN; categorical: None (undefined)
        probe = col.data[0][0] if col.data and col.data[0] else None
        return [(np.nan if isinstance(probe, float) else None)
                for _ in range(width)]

    def build_col(src, kind, rows):
        if kind == "num":
            width = max((len(r) for r in rows), default=1)
            dtype = bool if src.dtype == bool and not any(
                np.isnan(np.asarray(r, dtype=float)).any()
                for r in rows) else float
            out = np.full((len(rows), width), np.nan)
            for i, r in enumerate(rows):
                out[i, :len(r)] = np.asarray(r, dtype=float)
            return out.astype(dtype) if dtype == bool else out
        if hasattr(src, "_spawn"):
            return src._spawn([list(r) for r in rows])
        return type(src)([list(r) for r in rows])

    def key_val(v):
        """Hashable key scalar; None marks a missing key."""
        if isinstance(v, np.ndarray):
            if v.size != 1:
                raise EvalError("tablejoin: ستون کلید در هر سطر اسکالر "
                                "است")
            v = v.ravel()[0]
            if isinstance(v, (bool, np.bool_)):
                return bool(v)
            v = complex(v) if np.iscomplexobj(v) else float(v)
            if isinstance(v, float) and math.isnan(v):
                return None
            return v
        if isinstance(v, list):            # grid row
            if len(v) != 1:
                raise EvalError("tablejoin: ستون کلید در هر سطر اسکالر "
                                "است")
            v = v[0]
        if v is None:
            return None
        if isinstance(v, float) and math.isnan(v):
            return None
        if isinstance(v, np.ndarray):      # cell holding a scalar
            return key_val(v)
        if isinstance(v, str):
            return v
        t = H["text_of"](v)
        if t is not None:
            return t
        raise EvalError("tablejoin: مقدار کلید باید عدد یا متن باشد")

    def names_of(v, what):
        t = H["text_of"](v)
        if t is not None:
            return [t]
        if isinstance(v, CellArray):
            out = [H["text_of"](c) for c in v.flat_column_major()]
            if out and all(o is not None for o in out):
                return out
        if isinstance(v, StringArray):
            out = v.flat_column_major()
            if out and all(o is not None for o in out):
                return out
        raise EvalError(f"tablejoin: {what} نام ستون یا سلول نام‌هاست")

    def tablejoin(it, a):
        if len(a) < 2:
            raise EvalError("tablejoin دو جدول می‌خواهد: "
                            "[T, info] = tablejoin(T1, T2, 'Type', 'left')")
        T1, T2 = a[0], a[1]
        for T, nm in ((T1, "T1"), (T2, "T2")):
            if not isinstance(T, TableArray):
                raise EvalError(f"tablejoin: {nm} باید جدول (table) باشد")
        opts = H["name_value"]("tablejoin", list(a[2:]),
                               ["Type", "Keys", "LeftKeys", "RightKeys"])
        jtype = "inner"
        if "Type" in opts:
            t = H["text_of"](opts["Type"])
            if t is None or t.strip().lower() not in TYPES:
                raise EvalError("tablejoin: Type یکی از " +
                                " و ".join(TYPES) + " است")
            jtype = t.strip().lower()
        if "Keys" in opts and ("LeftKeys" in opts or "RightKeys" in opts):
            raise EvalError("tablejoin: یا Keys یا LeftKeys/RightKeys")
        if ("LeftKeys" in opts) != ("RightKeys" in opts):
            raise EvalError("tablejoin: LeftKeys و RightKeys با هم‌اند")
        if "LeftKeys" in opts:
            lk = names_of(opts["LeftKeys"], "LeftKeys")
            rk = names_of(opts["RightKeys"], "RightKeys")
            if len(lk) != len(rk):
                raise EvalError("tablejoin: شمار کلیدهای چپ و راست "
                                "برابر است")
        elif "Keys" in opts:
            lk = rk = names_of(opts["Keys"], "Keys")
        elif jtype == "cross":
            lk = rk = []
        else:
            lk = rk = [n for n in T1.names if n in T2.names]
            if not lk:
                raise EvalError("tablejoin: ستون مشترکی برای کلید نیست؛ "
                                "'Keys' را صریح بدهید")
        for k in lk:
            if k not in T1.names:
                raise EvalError(f"tablejoin: کلید '{k}' در T1 نیست")
        for k in rk:
            if k not in T2.names:
                raise EvalError(f"tablejoin: کلید '{k}' در T2 نیست")
        n1, n2 = height(T1), height(T2)
        if jtype == "cross" and n1 * n2 > 200000:
            raise EvalError("tablejoin: حاصل cross از 200000 سطر "
                            "می‌گذرد")
        cache1 = {n: col_rows(T1.cols[T1.names.index(n)], n1)
                  for n in T1.names}
        cache2 = {n: col_rows(T2.cols[T2.names.index(n)], n2)
                  for n in T2.names}

        def key_of(cache, keys, i):
            vals = tuple(key_val(cache[k][0][i]) for k in keys)
            return None if any(v is None for v in vals) else vals

        right = {}
        for j in range(n2):
            k = key_of(cache2, rk, j)
            if k is not None:
                right.setdefault(k, []).append(j)
        pairs, matched_l, matched_r = [], set(), set()
        if jtype == "cross":
            pairs = [(i, j) for i in range(n1) for j in range(n2)]
            matched_l, matched_r = set(range(n1)), set(range(n2))
        else:
            for i in range(n1):
                k = key_of(cache1, lk, i)
                js = right.get(k, []) if k is not None else []
                if js:
                    matched_l.add(i)
                    matched_r.update(js)
                    if jtype == "semi":
                        pairs.append((i, None))
                    elif jtype != "anti":
                        pairs.extend((i, j) for j in js)
                elif jtype in ("left", "full", "anti"):
                    pairs.append((i, None))
            if jtype in ("right", "full"):
                pairs.extend((None, j) for j in range(n2)
                             if j not in matched_r)
        # semi/anti keep left columns only; others keys once + extras
        if jtype in ("semi", "anti"):
            out_names = list(T1.names)
            out_cols = [build_col(T1.cols[T1.names.index(n)],
                                  cache1[n][1],
                                  [cache1[n][0][i] for i, _ in pairs])
                        for n in out_names]
        else:
            left_extra = [n for n in T1.names if n not in lk]
            right_extra = [n for n in T2.names if n not in rk]
            clash = set(left_extra) & set(right_extra)
            out_names, out_cols = [], []
            for kl, kr in zip(lk, rk):
                rows1, kind = cache1[kl]
                rows2, _ = cache2[kr]
                miss = missing_row(T1.cols[T1.names.index(kl)], kind)
                out_names.append(kl)
                out_cols.append(build_col(
                    T1.cols[T1.names.index(kl)], kind,
                    [rows1[i] if i is not None else
                     (rows2[j] if j is not None else miss)
                     for i, j in pairs]))
            for n in left_extra:
                rows, kind = cache1[n]
                miss = missing_row(T1.cols[T1.names.index(n)], kind)
                out_names.append(n + "_T1" if n in clash else n)
                out_cols.append(build_col(
                    T1.cols[T1.names.index(n)], kind,
                    [rows[i] if i is not None else miss
                     for i, j in pairs]))
            for n in right_extra:
                rows, kind = cache2[n]
                miss = missing_row(T2.cols[T2.names.index(n)], kind)
                out_names.append(n + "_T2" if n in clash else n)
                out_cols.append(build_col(
                    T2.cols[T2.names.index(n)], kind,
                    [rows[j] if j is not None else miss
                     for i, j in pairs]))
        T = TableArray(out_names, out_cols)
        fields = ["type", "leftRows", "rightRows", "outputRows",
                  "matchedLeft", "matchedRight", "unmatchedLeft",
                  "unmatchedRight", "keys"]
        row = {"type": jtype, "leftRows": num(n1), "rightRows": num(n2),
               "outputRows": num(len(pairs)),
               "matchedLeft": num(len(matched_l)),
               "matchedRight": num(len(matched_r)),
               "unmatchedLeft": num(n1 - len(matched_l)),
               "unmatchedRight": num(n2 - len(matched_r)),
               "keys": CellArray([[k] for k in lk])}
        return H["multi_out"](it, [T, StructArray(fields, [[row]])])

    return {"tablejoin": (
        tablejoin,
        "[T, info] = tablejoin(T1, T2, 'Type', 'left', 'Keys', 'id')\n"
        "پیوند کامل دو جدول: Type یکی از inner و left و right و full و "
        "semi و anti و cross است؛ کلید پیش‌فرض ستون‌های مشترک است و با "
        "LeftKeys و RightKeys نام کلید دو سو جدا می‌شود. کلید گمشده "
        "(NaN یا missing) هرگز جفت نمی‌شود، ستون هم‌نام غیرکلید پسوند "
        "_T1 و _T2 می‌گیرد و جای خالی مقدار گمشدهٔ همان نوع است. info "
        "شمار سطرها و جفت‌شده‌ها را گزارش می‌کند.\n"
        "مثال: T1 = table([1;2;3], [10;20;30], 'VariableNames', "
        "{'id','v'}); T2 = table([2;3;4], [200;300;400], "
        "'VariableNames', {'id','w'}); [T, info] = tablejoin(T1, T2, "
        "'Type', 'full')",
        (-1, 2), CAT)}
