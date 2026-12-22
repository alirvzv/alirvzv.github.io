"""Phase 877: loop fusion (loopfusion).

loopfusion(x, {'sqrt', 'add:1', 'square'}) applies a chain of
elementwise ops in a single pass over x: each element flows
through the whole chain while it is in a register, instead of
k full-array passes with k-1 temporary arrays.  info reports
the pass count (1), the naive pass count, and the modelled
temporary traffic saved.  Ops: sin cos exp log sqrt abs square
neg recip, and add:c mul:c pow:c with a numeric parameter.
"""


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]
    multi_out = H["multi_out"]
    StructArray = H["StructArray"]

    UNARY = ("sin", "cos", "exp", "log", "sqrt", "abs",
             "square", "neg", "recip")
    PARAM = ("add", "mul", "pow")

    def num(x):
        return np.array([[float(x)]])

    def parse_ops(value):
        if type(value).__name__ != "CellArray":
            raise EvalError(
                "loopfusion: عمل‌ها سلول رشته‌ای‌اند: "
                "{'sqrt', 'add:1'}")
        texts = []
        for row in value.data:
            for cell in row:
                text = H["text_of"](cell)
                if text is None:
                    raise EvalError(
                        "loopfusion: هر عمل رشته است")
                texts.append(text.strip().lower())
        if not texts or len(texts) > 50:
            raise EvalError(
                "loopfusion: میان 1 و 50 عمل لازم است")
        parsed = []
        for text in texts:
            if ":" in text:
                name, _, raw = text.partition(":")
                if name not in PARAM:
                    raise EvalError(
                        f"loopfusion: عمل '{name}' پارامتر نمی‌گیرد")
                try:
                    param = float(raw)
                except ValueError:
                    raise EvalError(
                        f"loopfusion: پارامتر '{text}' عددی است"
                    ) from None
                parsed.append((name, param))
            elif text in UNARY:
                parsed.append((text, float("nan")))
            elif text in PARAM:
                raise EvalError(
                    f"loopfusion: عمل '{text}' پارامتر می‌خواهد: "
                    f"'{text}:2'")
            else:
                raise EvalError(
                    "loopfusion: عمل شناخته نیست؛ عمل‌ها: "
                    + " ".join(UNARY + PARAM))
        return parsed

    def apply_op(op, param, v):
        with np.errstate(all="ignore"):
            if op == "sin":
                return float(np.sin(v))
            if op == "cos":
                return float(np.cos(v))
            if op == "exp":
                return float(np.exp(v))
            if op == "log":
                return float(np.log(v)) if v > 0 else (
                    float("-inf") if v == 0 else float("nan"))
            if op == "sqrt":
                return float(np.sqrt(v)) if v >= 0 \
                    else float("nan")
            if op == "abs":
                return abs(v)
            if op == "square":
                return v * v
            if op == "neg":
                return -v
            if op == "recip":
                return 1.0 / v if v != 0 else float("inf")
            if op == "add":
                return v + param
            if op == "mul":
                return v * param
            return float(np.float_power(v, param))

    def loop_fusion(it, a):
        if len(a) != 2 or H["text_of"](a[0]) is not None:
            raise EvalError(
                "loopfusion آرایه و سلول عمل‌ها می‌خواهد: "
                "[Y, info] = loopfusion(x, {'sqrt', 'add:1'})")
        arr = H["as_array"](a[0])
        if not isinstance(arr, np.ndarray) or arr.size == 0:
            raise EvalError("loopfusion: x آرایهٔ عددی ناتهی است")
        if arr.size > 2000000:
            raise EvalError("loopfusion: x بیش از اندازه بزرگ است")
        if np.iscomplexobj(arr) and np.any(arr.imag != 0):
            raise EvalError("loopfusion: x حقیقی است")
        arr = np.asarray(arr, dtype=float)
        ops = parse_ops(a[1])
        flat = arr.ravel()
        out = np.empty_like(flat)
        for i, value in enumerate(flat):
            v = float(value)
            for op, param in ops:
                v = apply_op(op, param, v)
            out[i] = v
        fields = ["passes", "naivePasses", "elements", "nOps",
                  "opsApplied", "tempBytesSaved"]
        row = {
            "passes": num(1),
            "naivePasses": num(len(ops)),
            "elements": num(flat.size),
            "nOps": num(len(ops)),
            "opsApplied": num(flat.size * len(ops)),
            "tempBytesSaved": num(
                (len(ops) - 1) * flat.size * 8 * 2),
        }
        info = StructArray(fields, [[row]])
        return multi_out(it, [out.reshape(arr.shape), info])

    return {
        "loopfusion": (
            loop_fusion,
            "[Y, info] = loopfusion(x, {'op1', 'op2', ...})\n"
            "همجوشی حلقه: زنجیرهٔ عمل‌های عنصری در یک گذر روی x "
            "اجرا می‌شود؛ هر عنصر همهٔ زنجیره را در ثبات می‌گذراند "
            "و آرایهٔ موقت میان عمل‌ها ساخته نمی‌شود. عمل‌ها: sin "
            "cos exp log sqrt abs square neg recip و add:c و "
            "mul:c و pow:c با پارامتر عددی. info شمار گذر (۱)، "
            "گذرهای روش ساده‌لوحانه و بایت موقت ذخیره‌شده را "
            "دارد.\n"
            "مثال: [Y, info] = loopfusion([0 1 4], "
            "{'sqrt', 'add:1', 'square'})",
            (2, 2), "سرعت و پروفایل"),
    }
