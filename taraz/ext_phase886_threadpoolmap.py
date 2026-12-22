"""Phase 886: thread pool map (threadpoolmap).

Elementwise map of a named scalar operation over a vector on a
real thread pool: the input is split into balanced contiguous
chunks (sizes differ by at most one), one chunk per worker, and
the results are gathered back in input order regardless of which
worker finished first.  Threads share memory, so no serialization
cost is paid; contrast processpoolmap (phase 887).
"""
import math
from concurrent.futures import ThreadPoolExecutor

_OPS = {
    "square": lambda v: v * v,
    "cube": lambda v: v * v * v,
    "sqrt": math.sqrt,
    "exp": math.exp,
    "sin": math.sin,
    "cos": math.cos,
    "log1p": math.log1p,
    "reciprocal": lambda v: 1.0 / v,
    "abs": abs,
}


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]
    multi_out = H["multi_out"]
    StructArray = H["StructArray"]
    CellArray = H["CellArray"]

    def num(x):
        return np.array([[float(x)]])

    def vector(value):
        if H["text_of"](value) is not None:
            raise EvalError("threadpoolmap: x بردار عددی است")
        arr = H["as_array"](value)
        if np.iscomplexobj(arr):
            if np.any(arr.imag != 0):
                raise EvalError("threadpoolmap: x مختلط نیست")
            arr = arr.real
        arr = np.asarray(arr, dtype=float)
        if arr.ndim != 2 or min(arr.shape) != 1 or arr.size == 0:
            raise EvalError("threadpoolmap: x بردار ناتهی است")
        if not np.all(np.isfinite(arr)):
            raise EvalError("threadpoolmap: x متناهی است")
        return arr

    def threadpoolmap(it, a):
        if not 2 <= len(a) <= 3:
            raise EvalError(
                "threadpoolmap دو یا سه ورودی می‌خواهد: "
                "[y, info] = threadpoolmap(x, workers, op)")
        x = vector(a[0])
        if x.size > 100000:
            raise EvalError("threadpoolmap: x بیش از اندازه است")
        try:
            wv = float(H["scalar"](a[1]))
        except EvalError:
            raise EvalError(
                "threadpoolmap: workers عدد صحیح است") from None
        if wv != int(wv) or not 1 <= wv <= 64:
            raise EvalError(
                "threadpoolmap: workers میان 1 و 64 است")
        workers = int(wv)
        op = "square"
        if len(a) == 3:
            op = H["text_of"](a[2])
            if op is None or op.strip().lower() not in _OPS:
                raise EvalError(
                    "threadpoolmap: op یکی از square cube sqrt exp "
                    "sin cos log1p reciprocal abs است")
            op = op.strip().lower()
        flat = x.ravel()
        if op == "sqrt" and np.any(flat < 0):
            raise EvalError("threadpoolmap: sqrt مقدار منفی ندارد")
        if op == "log1p" and np.any(flat <= -1):
            raise EvalError("threadpoolmap: log1p ورودی بزرگ‌تر از "
                            "-1 می‌خواهد")
        if op == "reciprocal" and np.any(flat == 0):
            raise EvalError(
                "threadpoolmap: reciprocal صفر ندارد")
        if op == "exp" and np.any(np.abs(flat) > 700):
            raise EvalError("threadpoolmap: exp سرریز می‌کند")
        n = flat.size
        chunks_used = min(workers, n)
        base, extra = divmod(n, chunks_used)
        sizes = [base + 1 if i < extra else base
                 for i in range(chunks_used)]
        bounds = []
        start = 0
        for size in sizes:
            bounds.append((start, start + size))
            start += size
        fn = _OPS[op]

        def run_chunk(bounds_pair):
            lo, hi = bounds_pair
            return [fn(float(v)) for v in flat[lo:hi]]

        with ThreadPoolExecutor(max_workers=chunks_used) as pool:
            pieces = list(pool.map(run_chunk, bounds))
        y = np.array([v for piece in pieces for v in piece],
                     dtype=float).reshape(x.shape)
        worker_of = np.zeros((1, n))
        for idx, (lo, hi) in enumerate(bounds):
            worker_of[0, lo:hi] = idx + 1
        fields = ["n", "workers", "chunksUsed", "chunkSizes",
                  "workerOf", "op"]
        row = {
            "n": num(n),
            "workers": num(workers),
            "chunksUsed": num(chunks_used),
            "chunkSizes": np.array([sizes], dtype=float),
            "workerOf": worker_of,
            "op": CellArray([[op]]),
        }
        info = StructArray(fields, [[row]])
        return multi_out(it, [y, info])

    return {
        "threadpoolmap": (
            threadpoolmap,
            "[y, info] = threadpoolmap(x, workers, op)\n"
            "نگاشت موازی عملیات اسکالر op بر بردار x با استخر نخ "
            "واقعی: ورودی به تکه‌های پیوستهٔ متوازن (اختلاف اندازه "
            "حداکثر یک) میان workers نخ تقسیم می‌شود و نتیجه‌ها "
            "به ترتیب ورودی گرد می‌آیند، هر نخ که زودتر تمام کند. "
            "op یکی از square (پیش‌فرض) cube sqrt exp sin cos "
            "log1p reciprocal abs است و شکل y همان شکل x است؛ "
            "info اندازهٔ تکه‌ها و نخ هر عنصر را دارد.\n"
            "مثال: [y, info] = threadpoolmap([1 2 3 4], 2, 'square')",
            (-1, 2), "جعبه‌ابزار مهندسی صنایع"),
    }
