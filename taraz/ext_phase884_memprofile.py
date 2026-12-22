"""Phase 884: memory profiling of the workspace (memprofile).

memprofile() measures every workspace variable (the pi/true/
inf-style constants excluded) and memprofile({'A','B'}) only
the named ones.  Numeric arrays cost numel*itemsize exactly
(double 8, logical 1, complex 16), char costs 2 bytes per
character as in MATLAB, and cell/struct contents are summed
recursively with a stated 64-byte per-element overhead model.
The table is sorted by bytes descending so the memory hog is
the first row.
"""


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]
    multi_out = H["multi_out"]
    StructArray = H["StructArray"]

    CONSTANTS = {"pi", "true", "false", "inf", "Inf", "nan",
                 "NaN", "i", "j"}
    OVERHEAD = 64

    def num(x):
        return np.array([[float(x)]])

    def measure(value):
        """(bytes, elements, class name)."""
        kind = type(value).__name__
        if isinstance(value, np.ndarray):
            return (int(value.size) * int(value.dtype.itemsize),
                    int(value.size),
                    "logical" if value.dtype == bool else "double")
        if isinstance(value, str):
            return 2 * len(value), len(value), "char"
        if kind == "CellArray":
            total = OVERHEAD * value.size
            elements = 0
            for row in value.data:
                for cell in row:
                    b, e, _ = measure(cell)
                    total += b
                    elements += e
            return total, elements, "cell"
        if kind == "StructArray":
            total = OVERHEAD * value.size
            elements = 0
            for row in value.data:
                for element in row:
                    for field_value in element.values():
                        b, e, _ = measure(field_value)
                        total += b
                        elements += e
            return total, elements, "struct"
        if kind == "FunctionHandle":
            return OVERHEAD, 1, "function_handle"
        if kind == "StringArray":
            chars = sum(len(x) for row in value.data
                        for x in row if x is not None)
            return 2 * chars + OVERHEAD * value.size, \
                int(value.size), "string"
        arr = H["as_array"](value)
        if isinstance(arr, np.ndarray):
            return measure(arr)
        return OVERHEAD, 1, kind.lower()

    def mem_profile(it, a):
        if len(a) > 1:
            raise EvalError(
                "memprofile حداکثر یک ورودی می‌خواهد: "
                "[total, info] = memprofile()")
        if a:
            if type(a[0]).__name__ != "CellArray":
                raise EvalError(
                    "memprofile: نام‌ها سلول رشته‌ای‌اند: {'A','B'}")
            names = []
            for row in a[0].data:
                for cell in row:
                    text = H["text_of"](cell)
                    if text is None:
                        raise EvalError(
                            "memprofile: هر نام رشته است")
                    names.append(text)
            missing = [n for n in names if n not in it.env]
            if missing:
                raise EvalError(
                    "memprofile: متغیر نیست: " + "، ".join(missing))
        else:
            names = [n for n in it.env if n not in CONSTANTS]
        rows = []
        for name in names:
            size, elements, cls = measure(it.env[name])
            rows.append((name, size, elements, cls))
        rows.sort(key=lambda r: -r[1])
        total = sum(r[1] for r in rows)
        table_fields = ["Name", "Bytes", "Elements", "Class",
                        "SharePercent"]
        table_rows = [{
            "Name": name,
            "Bytes": num(size),
            "Elements": num(elements),
            "Class": cls,
            "SharePercent": num(100.0 * size / total
                                if total else 0),
        } for name, size, elements, cls in rows]
        fields = ["totalBytes", "varCount", "largestName",
                  "largestBytes", "meanBytes", "table"]
        row = {
            "totalBytes": num(total),
            "varCount": num(len(rows)),
            "largestName": rows[0][0] if rows else "",
            "largestBytes": num(rows[0][1] if rows else 0),
            "meanBytes": num(total / len(rows) if rows else 0),
            "table": StructArray(table_fields,
                                 [[r] for r in table_rows])
                     if table_rows else StructArray(
                         table_fields, []),
        }
        info = StructArray(fields, [[row]])
        return multi_out(it, [num(total), info])

    return {
        "memprofile": (
            mem_profile,
            "[total, info] = memprofile()  یا  "
            "memprofile({'A','B'})\n"
            "نمایه‌سازی حافظهٔ فضای کاری: هر متغیر (جز ثابت‌های "
            "pi و true و inf و مانندشان) اندازه‌گیری می‌شود؛ "
            "آرایهٔ عددی دقیقاً numel×itemsize است (double هشت "
            "بایت، logical یک، مختلط شانزده)، char هر نویسه دو "
            "بایت و محتوای cell و struct بازگشتی با سربار مدل‌شدهٔ "
            "۶۴ بایت برای هر عنصر. جدول info.table نزولی با بایت "
            "مرتب است تا پرمصرف‌ترین متغیر سطر نخست باشد.\n"
            "مثال: A = zeros(10, 10); B = ones(1, 5); "
            "[total, info] = memprofile()",
            (-1, 2), "سرعت و پروفایل"),
    }
