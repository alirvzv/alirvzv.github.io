"""Phase 626: error handling beyond error/try/catch.

getReport / addCause / throwAsCaller are the MException operations
the core lacked; errorInfo and exceptionChain flatten an exception
(and its cause chain) into plain structs; tryCatch is the functional
form: run a handle, hand the caught exception to a handler handle
(or return a fallback value), with the exception as second output.
"""


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]
    text_of = H["text_of"]
    StructArray = H["StructArray"]
    CellArray = H["CellArray"]

    def num(x):
        return np.array([[float(x)]])

    def cellstr(names):
        names = list(names)
        return CellArray([[n] for n in names]) if names \
            else CellArray([])

    def need_exception(fname, v):
        if type(v).__name__ != "StructArray" or v.size != 1 \
                or "message" not in v.fields \
                or "identifier" not in v.fields:
            raise EvalError(
                f"{fname}: ساختار استثنا می‌خواهد (ME گرفته‌شده در "
                "catch یا ساختهٔ MException)")
        return v.data[0][0]

    def causes_of(row):
        cause = row.get("cause")
        if type(cause).__name__ != "CellArray":
            return []
        return [x for r in cause.data for x in r]

    def stack_frames(row):
        stack = row.get("stack")
        if type(stack).__name__ != "StructArray":
            return []
        frames = []
        for r in stack.data:
            for d in r:
                line = d.get("line")
                frames.append((
                    d.get("name", "") if isinstance(
                        d.get("name"), str) else "",
                    int(line.ravel()[0])
                    if type(line).__name__ == "ndarray"
                    and line.size == 1 else 0))
        return frames

    def report_lines(row, extended, depth):
        pad = "  " * depth
        ident = row.get("identifier") or ""
        message = row.get("message") or ""
        head = f"{pad}{ident}: {message}" if ident \
            else f"{pad}{message}"
        lines = [head]
        for name, line in stack_frames(row):
            where = name if name else "اسکریپت"
            lines.append(f"{pad}  در {where}، خط {line}")
        if extended:
            for cause in causes_of(row):
                if type(cause).__name__ == "StructArray" \
                        and cause.size == 1:
                    lines.append(f"{pad}علت:")
                    lines.extend(report_lines(
                        cause.data[0][0], extended, depth + 1))
        return lines

    def get_report(it, a):
        if len(a) not in (1, 2):
            raise EvalError(
                "getReport یک یا دو ورودی می‌خواهد: "
                "s = getReport(ME[, 'extended'])")
        row = need_exception("getReport", a[0])
        mode = text_of(a[1]) if len(a) == 2 else "extended"
        if mode not in ("basic", "extended"):
            raise EvalError(
                "getReport: حالت 'basic' یا 'extended' است")
        return "\n".join(report_lines(row, mode == "extended", 0))

    def add_cause(it, a):
        if len(a) != 2:
            raise EvalError(
                "addCause دو ورودی می‌خواهد: ME = addCause(ME, cause)")
        row = need_exception("addCause", a[0])
        need_exception("addCause", a[1])
        fields = list(a[0].fields)
        new_row = dict(row)
        existing = causes_of(row)
        existing.append(a[1])
        new_row["cause"] = CellArray([[c] for c in existing])
        if "cause" not in fields:
            fields.append("cause")
        return StructArray(fields, [[new_row]])

    def throw_as_caller(it, a):
        if len(a) != 1:
            raise EvalError(
                "throwAsCaller یک ورودی می‌خواهد: throwAsCaller(ME)")
        need_exception("throwAsCaller", a[0])
        # the core error() rethrows the struct with its identifier
        # and message; the stack is the throw point (documented)
        return it.call_named("error", [a[0]], 0)

    def error_info(it, a):
        if len(a) != 1:
            raise EvalError(
                "errorInfo یک ورودی می‌خواهد: info = errorInfo(ME)")
        row = need_exception("errorInfo", a[0])
        ident = row.get("identifier") or ""
        causes = causes_of(row)
        cause_ids = []
        for cause in causes:
            if type(cause).__name__ == "StructArray" and cause.size == 1:
                cause_ids.append(
                    cause.data[0][0].get("identifier") or "")
        fields = ["Identifier", "Message", "Components", "StackDepth",
                  "CauseCount", "CauseIdentifiers"]
        out = {
            "Identifier": ident,
            "Message": row.get("message") or "",
            "Components": cellstr(ident.split(":") if ident else []),
            "StackDepth": num(len(stack_frames(row))),
            "CauseCount": num(len(causes)),
            "CauseIdentifiers": cellstr(cause_ids),
        }
        return StructArray(fields, [[out]])

    def exception_chain(it, a):
        if len(a) != 1:
            raise EvalError(
                "exceptionChain یک ورودی می‌خواهد: "
                "t = exceptionChain(ME)")
        need_exception("exceptionChain", a[0])
        rows = []

        def walk(me, depth):
            row = me.data[0][0]
            rows.append({
                "Depth": num(depth),
                "Identifier": row.get("identifier") or "",
                "Message": row.get("message") or "",
            })
            for cause in causes_of(row):
                if type(cause).__name__ == "StructArray" \
                        and cause.size == 1:
                    walk(cause, depth + 1)

        walk(a[0], 0)
        return StructArray(["Depth", "Identifier", "Message"],
                           [[r] for r in rows])

    def exception_struct(it, exc):
        last = getattr(it, "_last_error", None)
        if last is not None:
            message = getattr(last, "message", str(exc))
            ident = getattr(last, "identifier", "") or ""
            line = getattr(last, "line", None) or 0
        else:
            message, ident, line = str(exc), "", 0
        stack = StructArray(
            ["file", "name", "line"],
            [[{"file": "", "name": "", "line": num(line)}]])
        return StructArray(
            ["message", "identifier", "stack"],
            [[{"message": message, "identifier": ident,
               "stack": stack}]])

    def empty_exception():
        stack = StructArray(["file", "name", "line"], [[]])
        return StructArray(
            ["message", "identifier", "stack"],
            [[{"message": "", "identifier": "", "stack": stack}]])

    def try_catch(it, a):
        if len(a) not in (1, 2) \
                or type(a[0]).__name__ != "FunctionHandle":
            raise EvalError(
                "tryCatch دستگیره می‌خواهد: "
                "[out, ME] = tryCatch(@() f(), @(ME) fallback)")
        try:
            out = it.call_handle(a[0], [], 1)
            return H["multi_out"](it, [out, empty_exception()])
        except EvalError as exc:
            me = exception_struct(it, exc)
            if len(a) == 1:
                return H["multi_out"](it, [H["empty_array"](), me])
            handler = a[1]
            if type(handler).__name__ == "FunctionHandle":
                out = it.call_handle(handler, [me], 1)
            else:
                out = handler
            return H["multi_out"](it, [out, me])

    demo = "try; error('taraz:bad', 'ورودی نادرست'); catch ME; end; "
    return {
        "getReport": (
            get_report,
            "s = getReport(ME)  یا  s = getReport(ME, 'basic')\n"
            "گزارش متنی استثنا: شناسه و پیام و قاب‌های پشته؛ حالت "
            "extended (پیش‌فرض) زنجیرهٔ علت‌ها را هم با تورفتگی "
            "می‌آورد و basic فقط خود خطاست.\n"
            f"مثال: {demo}s = getReport(ME)",
            (-1, 1), "خطا و هشدار"),
        "addCause": (
            add_cause,
            "ME = addCause(ME, causeME)\n"
            "استثنای علت را به زنجیرهٔ علت ME می‌افزاید (فیلد cause "
            "سلول ستونی) و ME تازه را برمی‌گرداند؛ اصل دست‌نخورده "
            "می‌ماند.\n"
            f"مثال: {demo}ME = addCause(ME, "
            "MException('taraz:root', 'ریشه'))",
            (2, 1), "خطا و هشدار"),
        "throwAsCaller": (
            throw_as_caller,
            "throwAsCaller(ME)\n"
            "استثنا را دوباره می‌اندازد با همان شناسه و پیام؛ پشتهٔ "
            "ثبت‌شده نقطهٔ انداختن است.\n"
            f"مثال: {demo}try; throwAsCaller(ME); catch ME2; "
            "s = ME2.identifier; end",
            (1, 0), "خطا و هشدار"),
        "errorInfo": (
            error_info,
            "info = errorInfo(ME)\n"
            "خلاصهٔ استثنا: Identifier و Message و Components "
            "(بخش‌های شناسهٔ دونقطه‌ای) و StackDepth و شمار و شناسهٔ "
            "علت‌های مستقیم.\n"
            f"مثال: {demo}info = errorInfo(ME)",
            (1, 1), "خطا و هشدار"),
        "exceptionChain": (
            exception_chain,
            "t = exceptionChain(ME)\n"
            "زنجیرهٔ استثنا و علت‌هایش تخت‌شده در ساختار ستونی "
            "(Depth و Identifier و Message)، ژرف‌پیما.\n"
            f"مثال: {demo}ME = addCause(ME, "
            "MException('taraz:root', 'ریشه')); t = exceptionChain(ME)",
            (1, 1), "خطا و هشدار"),
        "tryCatch": (
            try_catch,
            "[out, ME] = tryCatch(@() f(), @(ME) fallback)\n"
            "صورت تابعی try/catch: دستگیره بی‌ورودی اجرا می‌شود؛ "
            "موفقیت خروجی و ME تهی می‌دهد و خطا به دستگیرهٔ دوم "
            "می‌رسد (یا مقدار جایگزین برگردانده می‌شود) و ME گرفته‌شده "
            "خروجی دوم است. خطای خود دستگیرهٔ دوم پخش می‌شود.\n"
            "مثال: [out, ME] = tryCatch(@() error('taraz:x', 'bad'), "
            "@(ME) 0)",
            (-1, 2), "خطا و هشدار"),
    }
