"""Phase 893: parallel reduce (parallelreduce).

Tree reduction of a vector under an associative operation: each
worker reduces one balanced contiguous chunk to a partial, then
partials combine pairwise level by level (an odd partial carries
over unchanged).  Total operations are exactly n-1 whatever the
worker count; the span shrinks to ceil(log2(n)) steps.  For sum
the association order differs from a left-to-right sum, which is
the honest price -- and often the accuracy benefit -- of the
tree.
"""
import math


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]
    multi_out = H["multi_out"]
    StructArray = H["StructArray"]
    CellArray = H["CellArray"]

    def num(x):
        return np.array([[float(x)]])

    _OPS = {
        "sum": (lambda u, v: u + v, float),
        "prod": (lambda u, v: u * v, float),
        "max": (max, float),
        "min": (min, float),
    }

    def parallelreduce(it, a):
        if not 2 <= len(a) <= 3:
            raise EvalError(
                "parallelreduce دو یا سه ورودی می‌خواهد: "
                "[total, info] = parallelreduce(x, workers, op)")
        if H["text_of"](a[0]) is not None:
            raise EvalError("parallelreduce: x بردار عددی است")
        arr = H["as_array"](a[0])
        if np.iscomplexobj(arr):
            if np.any(arr.imag != 0):
                raise EvalError("parallelreduce: x مختلط نیست")
            arr = arr.real
        arr = np.asarray(arr, dtype=float)
        if arr.ndim != 2 or min(arr.shape) != 1 or arr.size == 0:
            raise EvalError("parallelreduce: x بردار ناتهی است")
        if not np.all(np.isfinite(arr)):
            raise EvalError("parallelreduce: x متناهی است")
        if arr.size > 1000000:
            raise EvalError("parallelreduce: x بیش از اندازه است")
        try:
            wv = float(H["scalar"](a[1]))
        except EvalError:
            raise EvalError(
                "parallelreduce: workers عدد صحیح است") from None
        if wv != int(wv) or not 1 <= wv <= 1024:
            raise EvalError(
                "parallelreduce: workers میان 1 و 1024 است")
        workers = int(wv)
        op = "sum"
        if len(a) == 3:
            op = H["text_of"](a[2])
            if op is None or op.strip().lower() not in _OPS:
                raise EvalError(
                    "parallelreduce: op یکی از sum prod max min "
                    "است")
            op = op.strip().lower()
        combine = _OPS[op][0]
        flat = [float(v) for v in arr.ravel()]
        n = len(flat)
        chunks_used = min(workers, n)
        base, extra = divmod(n, chunks_used)
        sizes = [base + 1 if i < extra else base
                 for i in range(chunks_used)]
        partials = []
        start = 0
        for size in sizes:
            acc = flat[start]
            for value in flat[start + 1:start + size]:
                acc = combine(acc, value)
            partials.append(acc)
            start += size
        level_rows = [list(partials)]
        current = list(partials)
        levels = 0
        while len(current) > 1:
            levels += 1
            nxt = []
            for i in range(0, len(current) - 1, 2):
                nxt.append(combine(current[i], current[i + 1]))
            if len(current) % 2:
                nxt.append(current[-1])
            current = nxt
            level_rows.append(list(current))
        total = current[0]
        width = max(len(r) for r in level_rows)
        level_values = np.full((len(level_rows), width), np.nan)
        for i, r in enumerate(level_rows):
            level_values[i, :len(r)] = r
        span_steps = math.ceil(math.log2(n)) if n > 1 else 0
        fields = ["partials", "chunkSizes", "levelValues",
                  "levels", "operations", "spanSteps", "n",
                  "workers", "chunksUsed", "op"]
        row = {
            "partials": np.array([partials], dtype=float),
            "chunkSizes": np.array([sizes], dtype=float),
            "levelValues": level_values,
            "levels": num(levels),
            "operations": num(n - 1),
            "spanSteps": num(span_steps),
            "n": num(n),
            "workers": num(workers),
            "chunksUsed": num(chunks_used),
            "op": CellArray([[op]]),
        }
        info = StructArray(fields, [[row]])
        return multi_out(it, [num(total), info])

    return {
        "parallelreduce": (
            parallelreduce,
            "[total, info] = parallelreduce(x, workers, op)\n"
            "کاهش موازی درختی بردار x زیر عمل شرکت‌پذیر op (یکی "
            "از sum پیش‌فرض، prod، max، min): هر کارگر یک تکهٔ "
            "متوازن را به جزئی فرومی‌کاهد و جزئی‌ها سطح‌به‌سطح "
            "دوتایی ترکیب می‌شوند (جزئی فرد بی‌تغییر بالا می‌رود). "
            "شمار عمل‌ها دقیقاً n-1 است و span به ceil(log2(n)) "
            "گام می‌رسد؛ info جزئی‌ها و مقادیر هر سطح درخت را "
            "دارد.\n"
            "مثال: [total, info] = parallelreduce(1:8, 4, 'sum')",
            (-1, 2), "جعبه‌ابزار مهندسی صنایع"),
    }
