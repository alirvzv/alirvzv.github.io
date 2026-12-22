"""Phase 584: cellstr2 -- clean/normalize a cellstr.

cellstr (core) only converts.  cellstr2 validates and cleans a
cell array of text (or string array / char matrix rows): trim,
drop empties, deduplicate (optionally case-insensitively, keeping
first occurrence) and sort by alpha/length/frequency, returning
the index map back to the original positions and a report.
"""
from collections import Counter


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]
    CellArray = H["CellArray"]
    StringArray = H["StringArray"]
    StructArray = H["StructArray"]
    CAT = "سلول‌آرایه"

    def num(x):
        return np.array([[float(x)]])

    def cellstr2(it, a):
        if not a:
            raise EvalError("cellstr2: [c, idx, info] = cellstr2(c, "
                            "'Unique', true, 'Sort', 'alpha')")
        opts = H["name_value"]("cellstr2", list(a[1:]),
                               ["Trim", "RemoveEmpty", "Unique",
                                "CaseInsensitive", "Sort"])
        flags = {}
        for name, default in (("Trim", True), ("RemoveEmpty", False),
                              ("Unique", False),
                              ("CaseInsensitive", False)):
            flags[name] = default
            if name in opts:
                try:
                    flags[name] = bool(H["scalar"](opts[name]))
                except EvalError:
                    raise EvalError(f"cellstr2: {name} منطقی است") \
                        from None
        sort = "none"
        if "Sort" in opts:
            t = H["text_of"](opts["Sort"])
            if t is None or t.strip().lower() not in (
                    "none", "alpha", "length", "frequency"):
                raise EvalError("cellstr2: Sort یکی از none و alpha و "
                                "length و frequency است")
            sort = t.strip().lower()
        v = a[0]
        if isinstance(v, str):
            items = [v]
        elif isinstance(v, (CellArray, StringArray)):
            items = []
            for x in v.flat_column_major():
                t = x if isinstance(x, str) else H["text_of"](x)
                if t is None:
                    raise EvalError("cellstr2: هر خانه متن باشد؛ خانهٔ "
                                    "گمشده یا غیرمتنی هست")
                items.append(t)
        elif hasattr(v, "cats"):
            items = []
            for x in v.flat_column_major():
                if x is None:
                    raise EvalError("cellstr2: ردهٔ تعریف‌نشده هست")
                items.append(x)
        else:
            raise EvalError("cellstr2: ورودی cellstr یا آرایهٔ رشته "
                            "باشد")
        entries = []                     # (text, original index 1-based)
        removed_empty = 0
        for i, t in enumerate(items):
            if flags["Trim"]:
                t = t.strip()
            if flags["RemoveEmpty"] and t == "":
                removed_empty += 1
                continue
            entries.append((t, i + 1))
        freq = Counter(t.lower() if flags["CaseInsensitive"] else t
                       for t, _ in entries)
        removed_dup = 0
        if flags["Unique"]:
            seen = set()
            kept = []
            for t, i in entries:
                key = t.lower() if flags["CaseInsensitive"] else t
                if key in seen:
                    removed_dup += 1
                    continue
                seen.add(key)
                kept.append((t, i))
            entries = kept
        if sort == "alpha":
            entries.sort(key=lambda e: (e[0].lower()
                                        if flags["CaseInsensitive"]
                                        else e[0], e[1]))
        elif sort == "length":
            entries.sort(key=lambda e: (len(e[0]), e[1]))
        elif sort == "frequency":
            entries.sort(key=lambda e: (
                -freq[e[0].lower() if flags["CaseInsensitive"]
                      else e[0]], e[1]))
        c = CellArray([[t] for t, _ in entries])
        idx = np.array([[float(i)] for _, i in entries]) \
            if entries else np.zeros((0, 1))
        fields = ["inputCount", "outputCount", "removedEmpty",
                  "removedDuplicates", "uniqueCount"]
        row = {"inputCount": num(len(items)),
               "outputCount": num(len(entries)),
               "removedEmpty": num(removed_empty),
               "removedDuplicates": num(removed_dup),
               "uniqueCount": num(len(freq))}
        return H["multi_out"](it, [c, idx,
                                   StructArray(fields, [[row]])])

    return {"cellstr2": (
        cellstr2,
        "[c, idx, info] = cellstr2(c, 'Unique', true, 'Sort', 'alpha')\n"
        "پاک‌سازی سلول رشته: 'Trim' فاصله‌های دو سر (پیش‌فرض روشن)، "
        "'RemoveEmpty' حذف تهی‌ها، 'Unique' یکتاسازی با نگه‌داشتن نخستین "
        "رخداد (با 'CaseInsensitive' بی‌حساسیت به حالت حروف) و 'Sort' "
        "مرتب‌سازی alpha و length و frequency. idx اندیس هر خروجی در "
        "ورودی اصلی است و info شمار حذف‌ها را گزارش می‌کند.\n"
        "مثال: [c, idx, info] = cellstr2({' b ';'a';'b';''}, 'Unique', "
        "true, 'RemoveEmpty', true, 'Sort', 'alpha')",
        (-1, 3), CAT)}
