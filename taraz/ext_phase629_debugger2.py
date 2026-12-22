"""Phase 629: debugger introspection.

dbstop/dbclear/dbstatus/dbstack exist in the core; this phase adds
a structured breakpoint list, a richer call-stack snapshot
(callStackInfo: arity, nested/package context per frame), a
one-shot call trace (traceCalls: profile exactly one call, leaving
the profiler state and data as they were), and a debug-state summary.
"""


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]
    StructArray = H["StructArray"]

    def num(x):
        return np.array([[float(x)]])

    def breakpoint_list(it, a):
        if a:
            raise EvalError(
                "breakpointList ورودی نمی‌گیرد: "
                "[t, info] = breakpointList()")
        fields = ["Function", "Line", "Condition"]
        rows = [{
            "Function": fname,
            "Line": num(line),
            "Condition": condition or "",
        } for (fname, line), condition
            in sorted(it._breakpoints.items())]
        table = StructArray(fields, [[r] for r in rows])
        info = StructArray(
            ["Count", "StopOnError"],
            [[{"Count": num(len(rows)),
               "StopOnError": H["logical_scalar"](
                   it._dbstop_error)}]])
        return H["multi_out"](it, [table, info])

    def call_stack_info(it, a):
        if a:
            raise EvalError(
                "callStackInfo ورودی نمی‌گیرد: t = callStackInfo()")
        fields = ["Depth", "Function", "Line", "NumInputs",
                  "NumOutputs", "IsNested", "Package"]
        rows = []
        frames = list(reversed(it._frames))  # innermost first
        for i, frame in enumerate(frames):
            rows.append({
                "Depth": num(i + 1),
                "Function": frame.get("name", ""),
                "Line": num(frame.get("line") or 0),
                "NumInputs": num(frame.get("nargin", 0)),
                "NumOutputs": num(frame.get("nargout", 0)),
                "IsNested": H["logical_scalar"](
                    frame.get("defn") is not None),
                "Package": frame.get("package") or "",
            })
        return StructArray(fields, [[r] for r in rows])

    def trace_calls(it, a):
        if not a or type(a[0]).__name__ != "FunctionHandle":
            raise EvalError(
                "traceCalls دستگیره می‌خواهد: "
                "[out, trace] = traceCalls(@f, x, ...)")
        saved_on = it._profile_on
        saved_data = it._profile_data
        saved_edges = it._profile_edges
        it._profile_on = True
        it._profile_data = {}
        it._profile_edges = {}
        try:
            out = it.call_handle(a[0], list(a[1:]), 1)
            data = it._profile_data
        finally:
            it._profile_on = saved_on
            it._profile_data = saved_data
            it._profile_edges = saved_edges
        fields = ["FunctionName", "NumCalls", "TotalTime", "SelfTime"]
        rows = [{
            "FunctionName": name,
            "NumCalls": num(calls),
            "TotalTime": num(total),
            "SelfTime": num(self_time),
            "_total": total,
        } for name, (calls, total, self_time) in data.items()]
        rows.sort(key=lambda r: -r["_total"])
        for r in rows:
            del r["_total"]
        trace = StructArray(fields, [[r] for r in rows])
        return H["multi_out"](it, [out, trace])

    def debug_info(it, a):
        if a:
            raise EvalError("debugInfo ورودی نمی‌گیرد: s = debugInfo()")
        last_error = getattr(it, "_last_error", None)
        fields = ["BreakpointCount", "StopOnError", "CallDepth",
                  "ProfileOn", "LastErrorIdentifier",
                  "LastWarningIdentifier"]
        row = {
            "BreakpointCount": num(len(it._breakpoints)),
            "StopOnError": H["logical_scalar"](it._dbstop_error),
            "CallDepth": num(len(it._frames)),
            "ProfileOn": H["logical_scalar"](it._profile_on),
            "LastErrorIdentifier": (
                getattr(last_error, "identifier", "") or ""
                if last_error is not None else ""),
            "LastWarningIdentifier": it._last_warning[1]
            if it._last_warning else "",
        }
        return StructArray(fields, [[row]])

    return {
        "breakpointList": (
            breakpoint_list,
            "[t, info] = breakpointList()\n"
            "نقاط توقف ثبت‌شده در ساختار ستونی (Function و Line و "
            "Condition) مرتب‌شده، و info با شمار و StopOnError "
            "(dbstop if error).\n"
            "مثال: dbstop in f at 3; [t, info] = breakpointList(); "
            "dbclear all",
            (0, 2), "فضای کاری و اشکال‌زدایی"),
        "callStackInfo": (
            call_stack_info,
            "t = callStackInfo()\n"
            "پشتهٔ فراخوانی جاری از درونی‌ترین قاب: Depth و Function و "
            "Line و شمار ورودی و خروجی و تو‌در‌تو بودن و بسته. در "
            "اسکریپت جدول تهی است.\n"
            "مثال: function y = f(x); t = callStackInfo(); "
            "y = t(1).NumInputs; end; r = f(3)",
            (0, 1), "فضای کاری و اشکال‌زدایی"),
        "traceCalls": (
            trace_calls,
            "[out, trace] = traceCalls(@f, x, ...)\n"
            "فقط همین یک فراخوانی را پروفایل می‌کند: خروجی تابع و "
            "جدول فراخوانی‌های درون آن (FunctionName و NumCalls و "
            "TotalTime و SelfTime). وضعیت و دادهٔ پروفایلر پیشین "
            "دست‌نخورده برمی‌گردد؛ اگر تابع خطا بدهد خطا پخش می‌شود.\n"
            "مثال: [out, trace] = traceCalls(@(x) sqrt(x)+1, 16)",
            (-1, 2), "فضای کاری و اشکال‌زدایی"),
        "debugInfo": (
            debug_info,
            "s = debugInfo()\n"
            "خلاصهٔ وضعیت اشکال‌زدایی: شمار نقاط توقف، StopOnError، "
            "ژرفای پشتهٔ فراخوانی، روشن‌بودن پروفایلر و شناسهٔ آخرین "
            "خطا و هشدار.\n"
            "مثال: s = debugInfo()",
            (0, 1), "فضای کاری و اشکال‌زدایی"),
    }
