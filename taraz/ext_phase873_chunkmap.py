"""Phase 873: chunked processing (chunkmap).

chunkmap(f, x, chunkSize) feeds a vector to f in bounded chunks
so peak memory stays at one chunk instead of the whole array.
The first chunk fixes the mode: a same-length result means map
(output keeps x's orientation), a scalar means per-chunk
reduction (output is one scalar per chunk).  Anything else is an
error, caught on the first chunk rather than halfway through.
"""


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]
    multi_out = H["multi_out"]
    StructArray = H["StructArray"]

    def num(x):
        return np.array([[float(x)]])

    def chunkmap(it, a):
        if len(a) != 3 or type(a[0]).__name__ != "FunctionHandle":
            raise EvalError(
                "chunkmap دستگیره و بردار و اندازهٔ تکه می‌خواهد: "
                "[Y, info] = chunkmap(@(c) c*2, x, 1000)")
        if H["text_of"](a[1]) is not None:
            raise EvalError("chunkmap: x بردار عددی است")
        arr = H["as_array"](a[1])
        if not isinstance(arr, np.ndarray) or arr.ndim != 2 \
                or min(arr.shape) != 1 or arr.size == 0:
            raise EvalError("chunkmap: x بردار ناتهی است")
        if arr.size > 5000000:
            raise EvalError("chunkmap: x بیش از اندازه بزرگ است")
        chunk_size = H["scalar"](a[2])
        if chunk_size != int(chunk_size) or chunk_size < 1:
            raise EvalError(
                "chunkmap: اندازهٔ تکه عدد صحیح مثبت است")
        chunk_size = int(chunk_size)
        column = arr.shape[1] == 1 and arr.shape[0] > 1
        flat = arr.ravel()
        pieces = []
        mode = None
        calls = 0
        peak = 0
        for start in range(0, flat.size, chunk_size):
            piece = flat[start:start + chunk_size]
            peak = max(peak, piece.size)
            fed = piece.reshape(-1, 1) if column \
                else piece.reshape(1, -1)
            got = H["as_array"](it.call_handle(a[0], [fed], 1))
            calls += 1
            if not isinstance(got, np.ndarray):
                raise EvalError(
                    "chunkmap: f آرایهٔ عددی برمی‌گرداند")
            if mode is None:
                if got.size == piece.size:
                    mode = "map"
                elif got.size == 1:
                    mode = "reduce"
                else:
                    raise EvalError(
                        "chunkmap: f برای هر تکه یا هم‌طول تکه یا "
                        "یک اسکالر برمی‌گرداند")
            if mode == "map" and got.size != piece.size:
                raise EvalError(
                    "chunkmap: در حالت نگاشت طول هر تکه ثابت است")
            if mode == "reduce" and got.size != 1:
                raise EvalError(
                    "chunkmap: در حالت کاهش هر تکه یک اسکالر است")
            pieces.append(np.asarray(got).ravel())
        joined = np.concatenate(pieces)
        if mode == "map":
            out = joined.reshape(arr.shape)
        else:
            out = joined.reshape(1, -1)
        itemsize = 16 if np.iscomplexobj(arr) else 8
        fields = ["mode", "nChunks", "chunkSize", "peakElements",
                  "peakBytes", "elements", "calls"]
        row = {
            "mode": mode,
            "nChunks": num(calls),
            "chunkSize": num(chunk_size),
            "peakElements": num(peak),
            "peakBytes": num(peak * itemsize),
            "elements": num(flat.size),
            "calls": num(calls),
        }
        info = StructArray(fields, [[row]])
        return multi_out(it, [out, info])

    return {
        "chunkmap": (
            chunkmap,
            "[Y, info] = chunkmap(f, x, chunkSize)\n"
            "پردازش تکه‌ای بردار x: هر بار حداکثر chunkSize عنصر "
            "به f داده می‌شود تا حافظهٔ اوج به یک تکه محدود بماند. "
            "تکهٔ نخست حالت را تعیین می‌کند: خروجی هم‌طول یعنی "
            "نگاشت (Y هم‌جهت x) و خروجی اسکالر یعنی کاهش هر تکه "
            "(یک عدد برای هر تکه)؛ هر شکل دیگر همان تکهٔ نخست "
            "خطاست. info شمار تکه و حافظهٔ اوج تکه را دارد.\n"
            "مثال: [Y, info] = chunkmap(@(c) sum(c), [1 2 3 4 5], 2)",
            (3, 2), "سرعت و پروفایل"),
    }
