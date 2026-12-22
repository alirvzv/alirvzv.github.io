"""Phase 585: structfun2 -- recursive structfun with reporting.

structfun (core) maps a function over the fields of a scalar struct.
structfun2 recurses into nested structs and struct arrays, can
restrict to named fields, passes the field path to a two-argument
function, and either stops on the first error or skips failing
leaves ('ErrorHandler', 'skip') while reporting every visited path.
"""
import math


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]
    CellArray = H["CellArray"]
    StringArray = H["StringArray"]
    StructArray = H["StructArray"]
    CAT = "ساختار"

    def num(x):
        return np.array([[float(x)]])

    def structfun2(it, a):
        if len(a) < 2:
            raise EvalError("structfun2: [T, info] = structfun2(@f, S, "
                            "'Recursive', true)")
        fun, S = a[0], a[1]
        if not isinstance(S, StructArray):
            raise EvalError("structfun2: ورودی دوم ساختار (struct) باشد")
        is_handle = hasattr(fun, "params") and hasattr(fun, "body")
        if not is_handle and H["text_of"](fun) is None:
            raise EvalError("structfun2: ورودی نخست دستگیرهٔ تابع "
                            "(@f) باشد")
        opts = H["name_value"]("structfun2", list(a[2:]),
                               ["Recursive", "Fields", "ErrorHandler",
                                "PassPath"])
        recursive = True
        if "Recursive" in opts:
            try:
                recursive = bool(H["scalar"](opts["Recursive"]))
            except EvalError:
                raise EvalError("structfun2: Recursive منطقی است") \
                    from None
        pass_path = False
        if "PassPath" in opts:
            try:
                pass_path = bool(H["scalar"](opts["PassPath"]))
            except EvalError:
                raise EvalError("structfun2: PassPath منطقی است") \
                    from None
        handler = "stop"
        if "ErrorHandler" in opts:
            t = H["text_of"](opts["ErrorHandler"])
            if t is None or t.strip().lower() not in ("stop", "skip"):
                raise EvalError("structfun2: ErrorHandler یکی از stop "
                                "و skip است")
            handler = t.strip().lower()
        only_fields = None
        if "Fields" in opts:
            v = opts["Fields"]
            if isinstance(v, (CellArray, StringArray)):
                only_fields = [x if isinstance(x, str)
                               else H["text_of"](x)
                               for x in v.flat_column_major()]
                if any(x is None for x in only_fields):
                    raise EvalError("structfun2: Fields سلول نام‌هاست")
            elif H["text_of"](v) is not None:
                only_fields = [H["text_of"](v)]
            else:
                raise EvalError("structfun2: Fields سلول نام‌هاست")

        paths, skipped = [], []

        def call(value, path):
            args = [value, path] if pass_path else [value]
            if is_handle:
                return it.call_handle(fun, args, 1)
            return it.call_named(H["text_of"](fun), args, 1)

        def walk(value, path, depth):
            if depth > 50:
                raise EvalError("structfun2: ژرفای ساختار از 50 گذشت")
            if isinstance(value, StructArray) and recursive:
                rows = []
                for i, row in enumerate(value.data):
                    out_row = []
                    for j, elem in enumerate(row):
                        suffix = "" if value.size == 1 else \
                            f"({i + 1},{j + 1})"
                        new_elem = {}
                        for f in value.fields:
                            if only_fields is not None and \
                                    f not in only_fields and \
                                    not isinstance(elem[f],
                                                   StructArray):
                                new_elem[f] = elem[f]
                                continue
                            new_elem[f] = walk(
                                elem[f], f"{path}{suffix}.{f}",
                                depth + 1)
                        out_row.append(new_elem)
                    rows.append(out_row)
                return StructArray(value.fields, rows)
            paths.append(path)
            try:
                return call(value, path)
            except Exception:
                if handler == "skip":
                    skipped.append(path)
                    return value
                raise

        # top level always walks fields even if Recursive false:
        # structfun semantics map f over fields of S itself.
        rows = []
        for i, row in enumerate(S.data):
            out_row = []
            for j, elem in enumerate(row):
                suffix = "" if S.size == 1 else f"({i + 1},{j + 1})"
                new_elem = {}
                for f in S.fields:
                    if only_fields is not None and \
                            f not in only_fields and \
                            not (recursive and isinstance(
                                elem[f], StructArray)):
                        new_elem[f] = elem[f]
                        continue
                    new_elem[f] = walk(elem[f], f"S{suffix}.{f}", 1)
                out_row.append(new_elem)
            rows.append(out_row)
        T = StructArray(S.fields, rows)
        fields = ["visited", "skipped", "paths"]
        row = {"visited": num(len(paths)),
               "skipped": num(len(skipped)),
               "paths": CellArray([[p] for p in paths])}
        return H["multi_out"](it, [T, StructArray(fields, [[row]])])

    return {"structfun2": (
        structfun2,
        "[T, info] = structfun2(@f, S, 'Recursive', true)\n"
        "اعمال تابع بر ساختار پیشرفته: با Recursive در ساختارهای تودرتو "
        "و آرایهٔ ساختار فرو می‌رود و f را بر هر برگ می‌نشاند؛ 'Fields' "
        "کار را به فیلدهای نام‌برده محدود، 'PassPath' مسیر فیلد را "
        "ورودی دوم f می‌کند و 'ErrorHandler' با 'skip' برگ خطادار را "
        "دست‌نخورده می‌گذارد. info شمار برگ‌ها و مسیرهای پیموده را "
        "گزارش می‌کند.\n"
        "مثال: S = struct('a', 3, 'b', struct('c', 4)); [T, info] = "
        "structfun2(@(v) v^2, S)",
        (-1, 2), CAT)}
