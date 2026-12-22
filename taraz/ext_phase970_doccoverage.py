"""Phase 970: documentation coverage report (doccoverage).

Measures the registered help registry (or a named subset): share
with a worked example, share with a call signature, share in the
full three-part shape, mean description length, the names still
missing an example, and per-category example coverage.
"""


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]
    multi_out = H["multi_out"]
    StructArray = H["StructArray"]
    CellArray = H["CellArray"]
    StringArray = H["StringArray"]

    def num(x):
        return np.array([[float(x)]])

    def texts(value):
        text = H["text_of"](value)
        if text is not None:
            return [text]
        if isinstance(value, CellArray):
            out = []
            for item in value.flat_column_major():
                item_text = H["text_of"](item)
                if item_text is None:
                    raise EvalError(
                        "doccoverage: نام‌ها فهرست متنی‌اند")
                out.append(item_text)
            return out
        if isinstance(value, StringArray):
            return list(value.flat_column_major())
        raise EvalError("doccoverage: نام‌ها فهرست متنی‌اند")

    def analyse(help_text):
        lines = [ln.strip() for ln in str(help_text).split("\n")]
        signature = lines[0] if lines else ""
        has_signature = "(" in signature and ")" in signature
        has_example = any(ln.startswith("مثال:") for ln in lines)
        description = " ".join(
            ln for ln in lines[1:]
            if ln and not ln.startswith("مثال:"))
        three_part = (len(lines) >= 3 and has_signature
                      and has_example and len(description) >= 10)
        return has_signature, has_example, three_part, \
            len(description)

    def doccoverage(it, a):
        if len(a) > 1:
            raise EvalError(
                "doccoverage حداکثر یک ورودی می‌خواهد: "
                "[pct, info] = doccoverage({'zeros', 'ones'})")
        import mr
        help_map = mr.BUILTIN_HELP
        if a:
            names = texts(a[0])
            if not names:
                raise EvalError("doccoverage: فهرست نام‌ها تهی است")
            unknown = [n for n in names if n not in help_map]
            if unknown:
                raise EvalError(
                    "doccoverage: تابع ناشناخته: "
                    + ", ".join(unknown[:5]))
            names = list(dict.fromkeys(names))
        else:
            names = sorted(help_map)
        stats = {n: analyse(help_map[n]) for n in names}
        total = len(names)
        n_example = sum(1 for s in stats.values() if s[1])
        n_signature = sum(1 for s in stats.values() if s[0])
        n_three = sum(1 for s in stats.values() if s[2])
        avg_desc = (sum(s[3] for s in stats.values()) / total
                    if total else 0.0)
        missing = sorted(n for n in names if not stats[n][1])
        category_names = []
        category_pct = []
        name_set = set(names)
        for title, members in getattr(mr, "_HELP_CATEGORIES", []):
            present = [m for m in members if m in name_set]
            if present:
                category_names.append(title)
                category_pct.append(
                    100.0 * sum(1 for m in present
                                if stats[m][1]) / len(present))
        pct = 100.0 * n_example / total if total else 100.0
        fields = ["total", "nWithExample", "pctExample",
                  "pctSignature", "pctThreePart", "avgDescChars",
                  "missingExample", "nMissingExample",
                  "categoryNames", "categoryPctExample"]
        row = {
            "total": num(total),
            "nWithExample": num(n_example),
            "pctExample": num(pct),
            "pctSignature": num(100.0 * n_signature / total
                                if total else 100.0),
            "pctThreePart": num(100.0 * n_three / total
                                if total else 100.0),
            "avgDescChars": num(avg_desc),
            "missingExample": CellArray(
                [[m] for m in missing[:100]]),
            "nMissingExample": num(len(missing)),
            "categoryNames": CellArray(
                [[c] for c in category_names]),
            "categoryPctExample": (
                np.array([category_pct], dtype=float)
                if category_pct else np.zeros((1, 0))),
        }
        info = StructArray(fields, [[row]])
        return multi_out(it, [num(pct), info])

    return {
        "doccoverage": (
            doccoverage,
            "[pct, info] = doccoverage(names)\n"
            "گزارش پوشش مستندات ثبت راهنما یا زیرمجموعهٔ نام‌برده: "
            "سهم دارای مثال اجراشدنی، سهم دارای امضای فراخوانی، "
            "سهم قالب کامل سه‌بخشی، میانگین طول توضیح، نام‌های "
            "بی‌مثال و پوشش مثال هر رده. بی‌ورودی همهٔ توابع "
            "سنجیده می‌شوند.\n"
            "مثال: [pct, info] = doccoverage({'zeros', 'ones'})",
            (-1, 2), "ابزار توسعه"),
    }
