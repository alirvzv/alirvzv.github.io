"""Phase 623: advanced anonymous functions.

feval / func2str / str2func / functions are the MATLAB handle
utilities the core lacked.  composeFunction, partialApply and
flipFunction build new real handles (captured by value, like any
anonymous function), and memoize caches a function's results by
argument value with hit/miss accounting (memoizeInfo) and a global
cache clear.  memoizedCall is memoize's engine, documented as such.
"""
import re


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

    def is_handle(v):
        return type(v).__name__ == "FunctionHandle"

    def need_handle(fname, v):
        if is_handle(v):
            return v
        name = text_of(v)
        if name is not None and re.fullmatch(
                r"[A-Za-z]\w*(\.[A-Za-z]\w*)*", name.strip()):
            return name.strip()  # named reference, resolved at call
        raise EvalError(
            f"{fname}: دستگیرهٔ تابع (@f یا @(x) ...) یا نام تابع "
            "می‌خواهد")

    def as_handle(it, fname, v):
        """A real FunctionHandle from a handle or a name."""
        got = need_handle(fname, v)
        if is_handle(got):
            return got
        return it.eval(("fhandle", got))

    def call_value(it, fname, v, args, requested):
        got = need_handle(fname, v)
        if is_handle(got):
            return it.call_handle(got, args, requested)
        return it.call_named(got, args, requested)

    def make_handle(it, source, injected):
        """Evaluate an anonymous-function literal with injected
        captured values, restoring the workspace afterwards.  The
        result is an ordinary handle: captures are by value."""
        saved = {}
        for key, val in injected.items():
            saved[key] = it.env[key] if key in it.env else None
            it.env[key] = val
        try:
            return it.call_named("eval", [source], 1)
        finally:
            for key, old in saved.items():
                if old is None:
                    try:
                        del it.env[key]
                    except KeyError:
                        pass
                else:
                    it.env[key] = old

    # ---- feval ------------------------------------------------------
    def feval(it, a):
        if not a:
            raise EvalError(
                "feval دست‌کم یک ورودی می‌خواهد: feval(f, x, ...)")
        requested = it._nout_stack[-1]
        return call_value(it, "feval", a[0], list(a[1:]), requested)

    # ---- func2str ---------------------------------------------------
    PRECEDENCE = {"||": 1, "&&": 2, "|": 3, "&": 4,
                  "==": 5, "~=": 5, "<": 5, ">": 5, "<=": 5, ">=": 5,
                  ":": 6, "+": 7, "-": 7,
                  "*": 8, "/": 8, "\\": 8, ".*": 8, "./": 8, ".\\": 8,
                  "^": 10, ".^": 10}

    def expr_str(node, parent_prec=0):
        kind = node[0]
        if kind == "num":
            x = node[1]
            if isinstance(x, complex):
                return f"{x.imag:g}i"
            return str(int(x)) if x == int(x) else repr(x)
        if kind == "str":
            return "'" + node[1].replace("'", "''") + "'"
        if kind == "string":
            return '"' + node[1].replace('"', '""') + '"'
        if kind == "var":
            return node[1]
        if kind == "colon":
            return ":"
        if kind == "fhandle":
            return "@" + node[1]
        if kind == "anon":
            return "@(%s) %s" % (",".join(node[1]),
                                  expr_str(node[2]))
        if kind == "bin":
            op = node[1]
            prec = PRECEDENCE.get(op, 8)
            left = expr_str(node[2], prec)
            right = expr_str(node[3], prec + (0 if op in ("^", ".^")
                                              else 1))
            text = f"{left}{op}{right}"
            return f"({text})" if prec < parent_prec else text
        if kind == "un":
            return node[1] + expr_str(node[2], 9)
        if kind == "transpose":
            return expr_str(node[1], 11) + ".'"
        if kind == "ctranspose":
            return expr_str(node[1], 11) + "'"
        if kind == "call":
            args = ",".join(expr_str(x) for x in node[2])
            return f"{node[1]}({args})"
        if kind == "call_expr":
            args = ",".join(expr_str(x) for x in node[2])
            return f"{expr_str(node[1], 11)}({args})"
        if kind == "cellindex":
            args = ",".join(expr_str(x) for x in node[2])
            return f"{expr_str(node[1], 11)}{{{args}}}"
        if kind == "field":
            if node[3]:
                return f"{expr_str(node[1], 11)}.({expr_str(node[2])})"
            return f"{expr_str(node[1], 11)}.{node[2]}"
        if kind == "range":
            step = f":{expr_str(node[2], 7)}" if node[2] is not None \
                else ""
            return f"{expr_str(node[1], 7)}{step}:{expr_str(node[3], 7)}"
        if kind == "matrix":
            rows = [" ".join(expr_str(c) for c in row)
                    for row in node[1]]
            return "[" + "; ".join(rows) + "]"
        if kind == "cell":
            rows = [", ".join(expr_str(c) for c in row)
                    for row in node[1]]
            return "{" + "; ".join(rows) + "}"
        return "..."

    def func_text(handle):
        if handle.nested is not None:
            return handle.nested.name
        if handle.name is not None:
            return handle.name
        return "@(%s) %s" % (",".join(handle.params),
                             expr_str(handle.body))

    def func2str(it, a):
        if len(a) != 1 or not is_handle(a[0]):
            raise EvalError(
                "func2str یک دستگیره می‌خواهد: s = func2str(@(x) x+1)")
        return func_text(a[0])

    # ---- str2func ---------------------------------------------------
    def str2func(it, a):
        if len(a) != 1 or text_of(a[0]) is None:
            raise EvalError(
                "str2func یک متن می‌خواهد: f = str2func('sqrt') یا "
                "str2func('@(x) x+1')")
        text = text_of(a[0]).strip()
        if re.fullmatch(r"[A-Za-z]\w*(\.[A-Za-z]\w*)*", text):
            return it.eval(("fhandle", text))
        m = re.fullmatch(r"@\s*\(([^)]*)\)\s*(.+)", text, re.S)
        if m and ";" not in text and "\n" not in text:
            params = [p.strip() for p in m.group(1).split(",")
                      if p.strip()]
            if all(re.fullmatch(r"[A-Za-z]\w*|~", p) for p in params):
                return it.call_named("eval", [text], 1)
        raise EvalError(
            "str2func: متن باید نام تابع ('sqrt' یا 'pkg.f') یا تابع "
            "بی‌نام تک‌عبارتی ('@(x) x+1') باشد")

    # ---- functions --------------------------------------------------
    def functions(it, a):
        if len(a) != 1 or not is_handle(a[0]):
            raise EvalError(
                "functions یک دستگیره می‌خواهد: s = functions(@(x) x+1)")
        handle = a[0]
        if handle.nested is not None:
            ftype = "nested"
            captured = {}
            for name in handle.nested.shared:
                try:
                    captured[name] = handle.nested.parent_scope[name]
                except KeyError:
                    pass
        elif handle.name is not None:
            ftype = "simple"
            captured = {}
        else:
            ftype = "anonymous"
            # the core captures the whole workspace; constants and
            # this phase's injected names are not user captures
            skip = {"pi", "true", "false", "inf", "Inf", "nan",
                    "NaN", "i", "j", "nargin", "nargout"}
            captured = {k: v for k, v in handle.captured.items()
                        if k not in skip
                        and not k.startswith("__taraz")}
        try:
            nin = it.declared_arity(handle, "nargin")
        except Exception:
            nin = -1
        try:
            nout = it.declared_arity(handle, "nargout")
        except Exception:
            nout = -1
        workspace = StructArray(
            list(captured), [[dict(captured)]]) if captured \
            else StructArray([], [[]])
        fields = ["function", "type", "file", "workspace",
                  "capturedNames", "numInputs", "numOutputs"]
        row = {
            "function": func_text(handle),
            "type": ftype,
            "file": "",
            "workspace": CellArray([[workspace]]),
            "capturedNames": cellstr(sorted(captured)),
            "numInputs": num(nin),
            "numOutputs": num(nout),
        }
        return StructArray(fields, [[row]])

    # ---- composition ------------------------------------------------
    def compose_function(it, a):
        if len(a) < 2:
            raise EvalError(
                "composeFunction دست‌کم دو تابع می‌خواهد: "
                "h = composeFunction(f, g) یعنی h(x) = f(g(x))")
        handles = [as_handle(it, "composeFunction", v) for v in a]
        result = handles[-1]
        for outer in reversed(handles[:-1]):
            result = make_handle(
                it,
                "@(varargin) __tarazOuter(__tarazInner(varargin{:}))",
                {"__tarazOuter": outer, "__tarazInner": result})
        return result

    def partial_apply(it, a):
        if not a:
            raise EvalError(
                "partialApply دست‌کم تابع می‌خواهد: "
                "h = partialApply(f, a) یعنی h(x) = f(a, x)")
        handle = as_handle(it, "partialApply", a[0])
        bound = CellArray([list(a[1:])])
        return make_handle(
            it,
            "@(varargin) __tarazFn(__tarazBound{:}, varargin{:})",
            {"__tarazFn": handle, "__tarazBound": bound})

    def flip_function(it, a):
        if len(a) != 1:
            raise EvalError(
                "flipFunction یک تابع می‌خواهد: h = flipFunction(f) "
                "یعنی h(a, b) = f(b, a)")
        handle = as_handle(it, "flipFunction", a[0])
        return make_handle(
            it,
            "@(__tarazA, __tarazB, varargin) "
            "__tarazFn(__tarazB, __tarazA, varargin{:})",
            {"__tarazFn": handle})

    # ---- memoize ----------------------------------------------------
    memo_registry = {}  # id -> {f, cache, hits, misses}
    memo_counter = [0]

    def cache_key(v):
        t = type(v).__name__
        if t == "ndarray":
            return ("nd", v.shape, str(v.dtype), v.tobytes())
        if isinstance(v, str):
            return ("char", v)
        if t == "StringArray":
            return ("string", tuple(tuple(row) for row in v.data))
        if t == "CellArray":
            return ("cell", tuple(tuple(cache_key(x) for x in row)
                                  for row in v.data))
        if t == "StructArray":
            return ("struct", tuple(v.fields), tuple(
                tuple(cache_key(d[f]) for f in v.fields)
                for row in v.data for d in row))
        if t == "ClassObject":
            if v.cls.handle:
                return ("handle", id(v.data[0][0]) if v.data else None)
            return ("object", v.cls.qualified_name, v.enum_member,
                    tuple(tuple(cache_key(val) for val in elem.values())
                          for row in v.data for elem in row))
        if t == "FunctionHandle":
            return ("fhandle", v.name, id(v))
        return ("other", t, id(v))

    def memoize(it, a):
        if len(a) != 1:
            raise EvalError(
                "memoize یک تابع می‌خواهد: mf = memoize(@(x) x^2)")
        handle = as_handle(it, "memoize", a[0])
        memo_counter[0] += 1
        mid = memo_counter[0]
        memo_registry[mid] = {"f": handle, "cache": {},
                              "hits": 0, "misses": 0}
        return make_handle(
            it,
            "@(varargin) memoizedCall(__tarazMemoId, varargin{:})",
            {"__tarazMemoId": num(mid)})

    def memoized_call(it, a):
        if not a:
            raise EvalError(
                "memoizedCall موتور memoize است؛ مستقیم صدا زده نمی‌شود")
        mid = int(H["scalar"](a[0]))
        entry = memo_registry.get(mid)
        if entry is None:
            raise EvalError(
                "memoizedCall: این دستگیرهٔ memoize شناخته نیست")
        key = tuple(cache_key(v) for v in a[1:])
        cache = entry["cache"]
        if key in cache:
            entry["hits"] += 1
            return cache[key]
        entry["misses"] += 1
        out = it.call_handle(entry["f"], list(a[1:]), 1)
        if len(cache) >= 10000:
            cache.pop(next(iter(cache)))  # evict oldest
        cache[key] = out
        return out

    def memoize_info(it, a):
        if len(a) != 1 or not is_handle(a[0]):
            raise EvalError(
                "memoizeInfo دستگیرهٔ ساختهٔ memoize می‌خواهد")
        mid = a[0].captured.get("__tarazMemoId")
        if mid is None:
            raise EvalError(
                "memoizeInfo: این دستگیره ساختهٔ memoize نیست")
        entry = memo_registry.get(int(float(mid.ravel()[0])))
        if entry is None:
            raise EvalError("memoizeInfo: حافظهٔ این دستگیره پاک شده است")
        fields = ["Function", "Hits", "Misses", "CacheSize"]
        row = {
            "Function": func_text(entry["f"]),
            "Hits": num(entry["hits"]),
            "Misses": num(entry["misses"]),
            "CacheSize": num(len(entry["cache"])),
        }
        return StructArray(fields, [[row]])

    def clear_all_memoized(it, a):
        if a:
            raise EvalError(
                "clearAllMemoizedCaches ورودی نمی‌گیرد")
        cleared = sum(len(e["cache"]) for e in memo_registry.values())
        for entry in memo_registry.values():
            entry["cache"].clear()
            entry["hits"] = 0
            entry["misses"] = 0
        return num(cleared)

    return {
        "feval": (
            feval,
            "y = feval(f, x, ...)  یا  y = feval('sqrt', 16)\n"
            "تابع را از روی دستگیره یا نام صدا می‌زند؛ شمار خروجی "
            "خواسته‌شده به تابع می‌رسد، پس [a, b] = feval(f, x) هم کار "
            "می‌کند.\n"
            "مثال: y = feval(@(x) x^2, 9)",
            (-1, -1), "تابع"),
        "func2str": (
            func2str,
            "s = func2str(f)\n"
            "متن دستگیره: برای تابع نام‌دار نامش و برای بی‌نام صورت "
            "'@(x) x+1' با پرانتزگذاری درست اولویت عملگرها.\n"
            "مثال: s = func2str(@(x) x*2+1)",
            (1, 1), "تابع"),
        "str2func": (
            str2func,
            "f = str2func('sqrt')  یا  f = str2func('@(x) x+1')\n"
            "از متن دستگیره می‌سازد: نام تابع (با بسته هم) یا تابع "
            "بی‌نام تک‌عبارتی؛ بدن تابع تا هنگام صدا زدن اجرا نمی‌شود.\n"
            "مثال: f = str2func('@(x) x+1'); y = f(41)",
            (1, 1), "تابع"),
        "functions": (
            functions,
            "s = functions(f)\n"
            "اطلاعات دستگیره: function (متن)، type "
            "(anonymous/nested/simple)، file، workspace (سلول حاوی "
            "ساختار متغیرهای گرفته‌شده)، capturedNames و شمار ورودی و "
            "خروجی اعلان‌شده (منفی یعنی varargin/varargout).\n"
            "مثال: a = 3; f = @(x) x+a; s = functions(f)",
            (1, 1), "تابع"),
        "composeFunction": (
            compose_function,
            "h = composeFunction(f, g)  یا  composeFunction(f, g, k)\n"
            "ترکیب تابع‌ها: h(x) = f(g(x)) و با سه تابع f(g(k(x)))؛ "
            "تابع درونی یک خروجی می‌دهد و دستگیرهٔ ساخته‌شده تابع "
            "بی‌نام معمولی است.\n"
            "مثال: h = composeFunction(@(x) x+1, @(x) x*2); y = h(10)",
            (-1, 1), "تابع"),
        "partialApply": (
            partial_apply,
            "h = partialApply(f, a, ...)\n"
            "کاربرد جزئی: ورودی‌های نخست f بسته می‌شوند و h بقیه را "
            "می‌گیرد؛ h(x) = f(a, x).\n"
            "مثال: h = partialApply(@(a, b) a*10+b, 4); y = h(2)",
            (-1, 1), "تابع"),
        "flipFunction": (
            flip_function,
            "h = flipFunction(f)\n"
            "دو ورودی نخست را جابه‌جا می‌کند: h(a, b, ...) = f(b, a, ...).\n"
            "مثال: h = flipFunction(@(a, b) a-b); y = h(3, 10)",
            (1, 1), "تابع"),
        "memoize": (
            memoize,
            "mf = memoize(f)\n"
            "نسخهٔ حافظه‌دار f: نتیجه برای هر دسته ورودی یک بار حساب و "
            "پس از آن از حافظه خوانده می‌شود (کلید بر پایهٔ مقدار "
            "ورودی‌ها، سقف 10000 ورودی با حذف قدیمی‌ترین). تابع "
            "تک‌خروجی است؛ آمار با memoizeInfo و پاک‌کردن با "
            "clearAllMemoizedCaches.\n"
            "مثال: mf = memoize(@(x) x^2); y = mf(9) + mf(9)",
            (1, 1), "تابع"),
        "memoizedCall": (
            memoized_call,
            "y = memoizedCall(id, x, ...)\n"
            "موتور درونی memoize است و مستقیم صدا زده نمی‌شود؛ "
            "دستگیرهٔ ساختهٔ memoize آن را صدا می‌زند.\n"
            "مثال: mf = memoize(@(x) x*2); y = mf(21)",
            (-1, 1), "تابع"),
        "memoizeInfo": (
            memoize_info,
            "info = memoizeInfo(mf)\n"
            "آمار دستگیرهٔ memoize: متن تابع اصلی، Hits و Misses و "
            "اندازهٔ حافظه.\n"
            "مثال: mf = memoize(@(x) x^2); y = mf(3) + mf(3); "
            "info = memoizeInfo(mf)",
            (1, 1), "تابع"),
        "clearAllMemoizedCaches": (
            clear_all_memoized,
            "n = clearAllMemoizedCaches()\n"
            "حافظهٔ همهٔ دستگیره‌های memoize را پاک و آمارشان را صفر "
            "می‌کند و شمار ورودی‌های پاک‌شده را برمی‌گرداند.\n"
            "مثال: mf = memoize(@(x) x^2); y = mf(3); "
            "n = clearAllMemoizedCaches()",
            (0, 1), "تابع"),
    }
