"""Phase 580: categorical2 -- advanced categorical recoding.

categorical (core) constructs and offers addcats/mergecats basics.
categorical2 recodes in one pass: merge groups into a target
('Merge' rows {a,b,target}), collapse rare categories below
'MinCount' or beyond 'TopK' into 'Other', rename pairs, drop unused
categories, order by count/alpha/given, and set ordinality.  The
report carries counts, proportions, the mode and Shannon entropy.
"""
import math


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]
    CellArray = H["CellArray"]
    StringArray = H["StringArray"]
    StructArray = H["StructArray"]
    CAT = "رده‌ای categorical"

    def num(x):
        return np.array([[float(x)]])

    def text_rows(v, what):
        if isinstance(v, (CellArray, StringArray)):
            rows = []
            for row in v.data:
                vals = [x if isinstance(x, str) else H["text_of"](x)
                        for x in row]
                if any(x is None for x in vals):
                    raise EvalError(f"categorical2: {what} سلول "
                                    "رشته‌هاست")
                rows.append(vals)
            return rows
        raise EvalError(f"categorical2: {what} سلول رشته‌هاست")

    def categorical2(it, a):
        if not a or not hasattr(a[0], "cats"):
            raise EvalError("categorical2 ورودی categorical می‌خواهد: "
                            "[C2, info] = categorical2(C, 'TopK', 3)")
        C = a[0]
        opts = H["name_value"]("categorical2", list(a[1:]),
                               ["Merge", "MinCount", "TopK", "Other",
                                "Rename", "OrderBy", "Ordinal",
                                "DropUnused"])
        cats = list(C.cats)
        grid = [list(row) for row in C.data]
        flat = [v for row in grid for v in row]
        other = "Other"
        if "Other" in opts:
            t = H["text_of"](opts["Other"])
            if t is None or not t:
                raise EvalError("categorical2: Other نام رده است")
            other = t
        # rename pairs {old,new; ...}
        if "Rename" in opts:
            for row in text_rows(opts["Rename"], "Rename"):
                if len(row) != 2:
                    raise EvalError("categorical2: هر سطر Rename دو "
                                    "نام دارد {قدیم, جدید}")
                old, new = row
                if old not in cats:
                    raise EvalError(f"categorical2: ردهٔ '{old}' نیست")
                if new in cats and new != old:
                    raise EvalError(f"categorical2: ردهٔ '{new}' از "
                                    "پیش هست")
                cats = [new if c == old else c for c in cats]
                grid = [[new if v == old else v for v in row]
                        for row in grid]
        # merge rows {a, b, ..., target}
        if "Merge" in opts:
            for row in text_rows(opts["Merge"], "Merge"):
                if len(row) < 2:
                    raise EvalError("categorical2: هر سطر Merge دست‌کم "
                                    "دو نام دارد")
                sources, target = row[:-1], row[-1]
                for s in sources:
                    if s not in cats:
                        raise EvalError(f"categorical2: ردهٔ '{s}' "
                                        "نیست")
                grid = [[target if v in sources else v for v in r]
                        for r in grid]
                cats = [c for c in cats if c not in sources]
                if target not in cats:
                    cats.append(target)
        flat = [v for row in grid for v in row]
        counts = {c: flat.count(c) for c in cats}
        # collapse rare / beyond TopK into Other
        collapse = set()
        if "MinCount" in opts:
            try:
                mc = float(H["scalar"](opts["MinCount"]))
            except EvalError:
                raise EvalError("categorical2: MinCount عدد صحیح مثبت "
                                "است") from None
            if mc < 1 or mc != int(mc):
                raise EvalError("categorical2: MinCount عدد صحیح مثبت "
                                "است")
            collapse |= {c for c in cats
                         if 0 < counts[c] < mc and c != other}
        if "TopK" in opts:
            try:
                k = float(H["scalar"](opts["TopK"]))
            except EvalError:
                raise EvalError("categorical2: TopK عدد صحیح مثبت است") \
                    from None
            if k < 1 or k != int(k):
                raise EvalError("categorical2: TopK عدد صحیح مثبت است")
            ranked = sorted((c for c in cats if counts[c] > 0),
                            key=lambda c: (-counts[c], cats.index(c)))
            collapse |= set(ranked[int(k):]) - {other}
        if collapse:
            grid = [[other if v in collapse else v for v in r]
                    for r in grid]
            cats = [c for c in cats if c not in collapse]
            if other not in cats:
                cats.append(other)
            flat = [v for row in grid for v in row]
            counts = {c: flat.count(c) for c in cats}
        drop_unused = True
        if "DropUnused" in opts:
            try:
                drop_unused = bool(H["scalar"](opts["DropUnused"]))
            except EvalError:
                raise EvalError("categorical2: DropUnused منطقی است") \
                    from None
        if drop_unused:
            cats = [c for c in cats if counts.get(c, 0) > 0]
        order_by = "given"
        if "OrderBy" in opts:
            t = H["text_of"](opts["OrderBy"])
            if t is None or t.strip().lower() not in (
                    "given", "count", "alpha"):
                raise EvalError("categorical2: OrderBy یکی از given و "
                                "count و alpha است")
            order_by = t.strip().lower()
        if order_by == "count":
            cats.sort(key=lambda c: (-counts.get(c, 0), c))
        elif order_by == "alpha":
            cats.sort()
        ordinal = bool(C.ordinal)
        if "Ordinal" in opts:
            try:
                ordinal = bool(H["scalar"](opts["Ordinal"]))
            except EvalError:
                raise EvalError("categorical2: Ordinal منطقی است") \
                    from None
        out = C._spawn(grid)
        out.cats = tuple(cats)
        out.ordinal = ordinal
        defined = [v for v in flat if v is not None]
        n = len(flat)
        props = [counts.get(c, 0) / len(defined) if defined else 0.0
                 for c in cats]
        entropy = -sum(p * math.log2(p) for p in props if p > 0)
        mode = max(cats, key=lambda c: counts.get(c, 0)) if cats else ""
        fields = ["categories", "counts", "proportions", "mode",
                  "entropyBits", "undefined", "categoryCount"]
        row = {"categories": CellArray([[c] for c in cats]),
               "counts": np.array([[float(counts.get(c, 0))]
                                   for c in cats]),
               "proportions": np.array([[p] for p in props]),
               "mode": mode, "entropyBits": num(entropy),
               "undefined": num(n - len(defined)),
               "categoryCount": num(len(cats))}
        return H["multi_out"](it, [out, StructArray(fields, [[row]])])

    return {"categorical2": (
        categorical2,
        "[C2, info] = categorical2(C, 'TopK', 3, 'OrderBy', 'count')\n"
        "بازکدگذاری پیشرفتهٔ رده‌ای: 'Merge' سطرهای {a,b,هدف} را ادغام، "
        "'MinCount' و 'TopK' رده‌های کم‌فراوان را در 'Other' جمع، "
        "'Rename' جفت‌های نام را عوض و 'OrderBy' ترتیب رده‌ها را "
        "(given و count و alpha) می‌چیند؛ رده‌های بی‌کاربرد حذف و "
        "'Ordinal' ترتیبی‌بودن را می‌نشاند. info شمار و سهم هر رده، "
        "نما و آنتروپی شانون را گزارش می‌کند.\n"
        "مثال: C = categorical({'a';'b';'a';'c';'a';'b'}); "
        "[C2, info] = categorical2(C, 'TopK', 2, 'OrderBy', 'count')",
        (-1, 2), CAT)}
