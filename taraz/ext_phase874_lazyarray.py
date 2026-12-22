"""Phase 874: lazy arrays (lazyarray / lazyOp / lazyEval).

lazyarray(A) wraps data without computing anything; lazyOp
appends an elementwise operation to the deferred chain (the
original is untouched, value semantics); lazyEval runs the whole
chain in ONE fused pass over the elements, so a chain of k ops
touches memory once instead of k times.  Unary ops: sin cos exp
log sqrt abs square neg recip.  Parametric ops: add mul pow with
a scalar parameter.
"""


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]
    multi_out = H["multi_out"]
    StructArray = H["StructArray"]
    CellArray = H["CellArray"]

    UNARY = ("sin", "cos", "exp", "log", "sqrt", "abs",
             "square", "neg", "recip")
    PARAM = ("add", "mul", "pow")
    FIELDS = ["data", "ops", "params", "nOps", "evaluated",
              "shape", "elements"]

    def num(x):
        return np.array([[float(x)]])

    def make(data, ops, params):
        row = {
            "data": data,
            "ops": CellArray([[op] for op in ops]) if ops
                   else CellArray([]),
            "params": np.array([params], dtype=float) if params
                      else np.zeros((1, 0)),
            "nOps": num(len(ops)),
            "evaluated": num(0),
            "shape": np.array([[data.shape[0], data.shape[1]]],
                              dtype=float),
            "elements": num(data.size),
        }
        return StructArray(FIELDS, [[row]])

    def unpack(value, fname):
        if type(value).__name__ != "StructArray" \
                or value.size != 1 \
                or not {"data", "ops", "params"} <= set(value.fields):
            raise EvalError(
                f"{fname}: آرایهٔ تنبل می‌خواهد "
                "(ساختهٔ lazyarray)")
        row = value.data[0][0]
        ops_cell = row["ops"]
        ops = [ops_cell.data[i][0]
               for i in range(ops_cell.shape[0])] \
            if type(ops_cell).__name__ == "CellArray" else []
        params = [float(v) for v in
                  np.asarray(row["params"], dtype=float).ravel()]
        return row["data"], ops, params

    def lazy_array(it, a):
        if len(a) != 1 or H["text_of"](a[0]) is not None:
            raise EvalError(
                "lazyarray یک آرایهٔ عددی می‌خواهد: "
                "L = lazyarray(A)")
        arr = H["as_array"](a[0])
        if not isinstance(arr, np.ndarray) or arr.size == 0:
            raise EvalError("lazyarray: A آرایهٔ عددی ناتهی است")
        if arr.size > 2000000:
            raise EvalError("lazyarray: A بیش از اندازه بزرگ است")
        if np.iscomplexobj(arr) and np.any(arr.imag != 0):
            raise EvalError("lazyarray: A حقیقی است")
        return make(np.asarray(arr, dtype=float), [], [])

    def lazy_op(it, a):
        if len(a) not in (2, 3):
            raise EvalError(
                "lazyOp آرایهٔ تنبل و نام عمل می‌خواهد: "
                "L2 = lazyOp(L, 'sqrt')")
        data, ops, params = unpack(a[0], "lazyOp")
        op = H["text_of"](a[1])
        if op is None:
            raise EvalError("lazyOp: نام عمل رشته است")
        op = op.strip().lower()
        if op in UNARY:
            if len(a) == 3:
                raise EvalError(
                    f"lazyOp: عمل '{op}' پارامتر نمی‌گیرد")
            param = float("nan")
        elif op in PARAM:
            if len(a) != 3:
                raise EvalError(
                    f"lazyOp: عمل '{op}' پارامتر اسکالر می‌خواهد")
            param = float(H["scalar"](a[2]))
        else:
            raise EvalError(
                "lazyOp: عمل شناخته نیست؛ عمل‌ها: "
                + " ".join(UNARY + PARAM))
        if len(ops) >= 100:
            raise EvalError("lazyOp: زنجیره بیش از 100 عمل است")
        return make(data, ops + [op], params + [param])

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

    def lazy_eval(it, a):
        if len(a) != 1:
            raise EvalError(
                "lazyEval یک آرایهٔ تنبل می‌خواهد: "
                "[Y, info] = lazyEval(L)")
        data, ops, params = unpack(a[0], "lazyEval")
        arr = np.asarray(data, dtype=float)
        flat = arr.ravel()
        out = np.empty_like(flat)
        for i, value in enumerate(flat):
            v = float(value)
            for op, param in zip(ops, params):
                v = apply_op(op, param, v)
            out[i] = v
        fields = ["nOps", "passes", "naivePasses", "elements",
                  "opsApplied"]
        row = {
            "nOps": num(len(ops)),
            "passes": num(1),
            "naivePasses": num(max(len(ops), 1)),
            "elements": num(flat.size),
            "opsApplied": num(flat.size * len(ops)),
        }
        info = StructArray(fields, [[row]])
        return multi_out(it, [out.reshape(arr.shape), info])

    return {
        "lazyarray": (
            lazy_array,
            "L = lazyarray(A)\n"
            "آرایهٔ تنبل: داده را بی‌هیچ محاسبه‌ای می‌پیچد تا "
            "عمل‌ها با lazyOp روی آن انباشته شوند و سرانجام "
            "lazyEval همه را در یک گذر اجرا کند. L.nOps شمار "
            "عمل‌های معوق و L.evaluated صفر است تا وقتی ارزیابی "
            "شود.\n"
            "مثال: L = lazyarray([1 4 9])",
            (1, 1), "سرعت و پروفایل"),
        "lazyOp": (
            lazy_op,
            "L2 = lazyOp(L, 'op' [, param])\n"
            "یک عمل عنصری به زنجیرهٔ معوق می‌افزاید و آرایهٔ تنبل "
            "تازه برمی‌گرداند؛ L دست‌نخورده می‌ماند و هیچ محاسبه‌ای "
            "انجام نمی‌شود. عمل‌های بی‌پارامتر: sin cos exp log "
            "sqrt abs square neg recip؛ با پارامتر اسکالر: add "
            "mul pow.\n"
            "مثال: L = lazyOp(lazyarray([1 4 9]), 'sqrt')",
            (-1, 1), "سرعت و پروفایل"),
        "lazyEval": (
            lazy_eval,
            "[Y, info] = lazyEval(L)\n"
            "زنجیرهٔ معوق را در یک گذر همجوش روی عنصرها اجرا "
            "می‌کند: k عمل، یک بار لمس حافظه، نه k بار. info شمار "
            "عمل و گذر (همیشه ۱) و گذرهای روش ساده‌لوحانه را "
            "دارد.\n"
            "مثال: [Y, info] = lazyEval(lazyOp("
            "lazyOp(lazyarray([1 4 9]), 'sqrt'), 'add', 10))",
            (1, 2), "سرعت و پروفایل"),
    }
