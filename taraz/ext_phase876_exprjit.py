"""Phase 876: expression JIT to Python bytecode (exprjit).

exprjit('2*x+sin(y)', x, y) parses the expression, validates it
against a whitelist AST (arithmetic, unary minus, and the calls
sin cos exp log sqrt abs tanh; names x y z pi e only), compiles
it once to a Python code object, caches the bytecode by source
text, and evaluates it vectorized over the broadcast inputs.
Anything outside the whitelist is rejected before compilation,
so the compiled code can only do arithmetic.
"""
import ast
import dis
import math

_FUNCS = ("sin", "cos", "exp", "log", "sqrt", "abs", "tanh")
_VARS = ("x", "y", "z")


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]
    multi_out = H["multi_out"]
    StructArray = H["StructArray"]
    CellArray = H["CellArray"]
    cache = {}

    def num(x):
        return np.array([[float(x)]])

    def validate(node, used):
        if isinstance(node, ast.Expression):
            validate(node.body, used)
        elif isinstance(node, ast.BinOp) and isinstance(
                node.op, (ast.Add, ast.Sub, ast.Mult, ast.Div,
                          ast.Pow, ast.Mod)):
            validate(node.left, used)
            validate(node.right, used)
        elif isinstance(node, ast.UnaryOp) and isinstance(
                node.op, (ast.UAdd, ast.USub)):
            validate(node.operand, used)
        elif isinstance(node, ast.Call) and isinstance(
                node.func, ast.Name) and node.func.id in _FUNCS \
                and len(node.args) == 1 and not node.keywords:
            validate(node.args[0], used)
        elif isinstance(node, ast.Name) and node.id in \
                _VARS + ("pi", "e"):
            if node.id in _VARS:
                used.add(node.id)
        elif isinstance(node, ast.Constant) and isinstance(
                node.value, (int, float)) \
                and not isinstance(node.value, bool):
            pass
        else:
            raise EvalError(
                "exprjit: عبارت فقط حساب و sin cos exp log sqrt "
                "abs tanh و متغیرهای x و y و z و pi و e را دارد")

    def expr_jit(it, a):
        if not 2 <= len(a) <= 4:
            raise EvalError(
                "exprjit عبارت و یک تا سه آرایه می‌خواهد: "
                "[Y, info] = exprjit('2*x+1', x)")
        source = H["text_of"](a[0])
        if source is None or not source.strip():
            raise EvalError("exprjit: عبارت رشته است")
        if len(source) > 500:
            raise EvalError("exprjit: عبارت بیش از اندازه بلند است")
        inputs = []
        for value in a[1:]:
            if H["text_of"](value) is not None:
                raise EvalError("exprjit: ورودی‌ها آرایهٔ عددی‌اند")
            arr = H["as_array"](value)
            if not isinstance(arr, np.ndarray) or arr.size == 0:
                raise EvalError(
                    "exprjit: ورودی‌ها آرایهٔ عددی ناتهی‌اند")
            if np.iscomplexobj(arr) and np.any(arr.imag != 0):
                raise EvalError("exprjit: ورودی‌ها حقیقی‌اند")
            inputs.append(np.asarray(arr, dtype=float))
        try:
            broadcast = np.broadcast_arrays(*inputs)
        except ValueError:
            raise EvalError(
                "exprjit: ابعاد ورودی‌ها با هم نمی‌خواند") from None
        if broadcast[0].size > 5000000:
            raise EvalError("exprjit: ورودی بیش از اندازه بزرگ است")
        python_source = source.replace(".^", "**").replace(
            ".*", "*").replace("./", "/").replace("^", "**")
        cache_hit = python_source in cache
        if cache_hit:
            code, used = cache[python_source]
        else:
            try:
                tree = ast.parse(python_source, mode="eval")
            except SyntaxError:
                raise EvalError(
                    "exprjit: عبارت از نظر نحوی نادرست است") from None
            if sum(1 for _ in ast.walk(tree)) > 200:
                raise EvalError(
                    "exprjit: عبارت بیش از اندازه پیچیده است")
            used = set()
            validate(tree, used)
            code = compile(tree, "<exprjit>", "eval")
            if len(cache) >= 256:
                cache.clear()
            cache[python_source] = (code, used)
        needed = [v for v in _VARS if v in used]
        if needed and _VARS.index(needed[-1]) >= len(inputs):
            raise EvalError(
                "exprjit: عبارت متغیری می‌خواهد که داده نشده است")
        env = {"__builtins__": {}, "pi": math.pi, "e": math.e,
               "sin": np.sin, "cos": np.cos, "exp": np.exp,
               "log": np.log, "sqrt": np.sqrt, "abs": np.abs,
               "tanh": np.tanh}
        for name, arr in zip(_VARS, broadcast):
            env[name] = arr
        with np.errstate(all="ignore"):
            result = eval(code, env)
        out = np.asarray(result, dtype=float)
        if out.shape == ():
            out = np.full(broadcast[0].shape, float(out))
        fields = ["nInstructions", "cacheHit", "vars", "nVars",
                  "elements", "compiled"]
        row = {
            "nInstructions": num(
                len(list(dis.get_instructions(code)))),
            "cacheHit": num(1 if cache_hit else 0),
            "vars": CellArray([[v] for v in needed]) if needed
                    else CellArray([]),
            "nVars": num(len(needed)),
            "elements": num(out.size),
            "compiled": num(1),
        }
        info = StructArray(fields, [[row]])
        return multi_out(it, [out, info])

    return {
        "exprjit": (
            expr_jit,
            "[Y, info] = exprjit('expr', x [, y [, z]])\n"
            "کامپایلر عبارت ساده (JIT): عبارت رشته‌ای پس از "
            "راستی‌آزمایی فهرست سفید (حساب و sin cos exp log sqrt "
            "abs tanh و متغیرهای x و y و z و ثابت‌های pi و e) یک "
            "بار به بایت‌کد پایتون کامپایل و بر پایهٔ متن عبارت "
            "یادسپاری می‌شود، سپس برداری روی ورودی‌های هم‌پخش "
            "اجرا می‌شود؛ توان با ^ یا ** است. info شمار دستور "
            "بایت‌کد و cacheHit و متغیرهای به‌کاررفته را دارد.\n"
            "مثال: [Y, info] = exprjit('2*x+1', [1 2 3])",
            (-1, 2), "سرعت و پروفایل"),
    }
