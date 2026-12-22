"""Phase 887: process pool map (processpoolmap).

The same balanced-chunk elementwise map as threadpoolmap, but on
a real process pool: each chunk is pickled, sent to a worker
process (no shared memory, no GIL), computed there and pickled
back.  info reports the exact pickle byte count of the chunks
sent, which is the serialization price threads do not pay.  If
the platform refuses to spawn processes, the map falls back to
serial execution and info.usedProcesses says so honestly.
"""
import math
import pickle
import sys
import types
from concurrent.futures import ProcessPoolExecutor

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


def _apply_chunk(task):
    op, values = task
    fn = _OPS[op]
    return [fn(float(v)) for v in values]


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]
    multi_out = H["multi_out"]
    StructArray = H["StructArray"]
    CellArray = H["CellArray"]
    # The extension loader execs this module without registering
    # it in sys.modules; pickle needs the worker function to be
    # importable by qualified name in the child process.
    module = types.ModuleType(__name__)
    module.__dict__.update(globals())
    sys.modules[__name__] = module

    def num(x):
        return np.array([[float(x)]])

    def vector(value):
        if H["text_of"](value) is not None:
            raise EvalError("processpoolmap: x بردار عددی است")
        arr = H["as_array"](value)
        if np.iscomplexobj(arr):
            if np.any(arr.imag != 0):
                raise EvalError("processpoolmap: x مختلط نیست")
            arr = arr.real
        arr = np.asarray(arr, dtype=float)
        if arr.ndim != 2 or min(arr.shape) != 1 or arr.size == 0:
            raise EvalError("processpoolmap: x بردار ناتهی است")
        if not np.all(np.isfinite(arr)):
            raise EvalError("processpoolmap: x متناهی است")
        return arr

    def processpoolmap(it, a):
        if not 2 <= len(a) <= 3:
            raise EvalError(
                "processpoolmap دو یا سه ورودی می‌خواهد: "
                "[y, info] = processpoolmap(x, workers, op)")
        x = vector(a[0])
        if x.size > 20000:
            raise EvalError("processpoolmap: x بیش از اندازه است")
        try:
            wv = float(H["scalar"](a[1]))
        except EvalError:
            raise EvalError(
                "processpoolmap: workers عدد صحیح است") from None
        if wv != int(wv) or not 1 <= wv <= 8:
            raise EvalError(
                "processpoolmap: workers میان 1 و 8 است")
        workers = int(wv)
        op = "square"
        if len(a) == 3:
            op = H["text_of"](a[2])
            if op is None or op.strip().lower() not in _OPS:
                raise EvalError(
                    "processpoolmap: op یکی از square cube sqrt exp "
                    "sin cos log1p reciprocal abs است")
            op = op.strip().lower()
        flat = x.ravel()
        if op == "sqrt" and np.any(flat < 0):
            raise EvalError("processpoolmap: sqrt مقدار منفی ندارد")
        if op == "log1p" and np.any(flat <= -1):
            raise EvalError("processpoolmap: log1p ورودی بزرگ‌تر "
                            "از -1 می‌خواهد")
        if op == "reciprocal" and np.any(flat == 0):
            raise EvalError(
                "processpoolmap: reciprocal صفر ندارد")
        if op == "exp" and np.any(np.abs(flat) > 700):
            raise EvalError("processpoolmap: exp سرریز می‌کند")
        n = flat.size
        chunks_used = min(workers, n)
        base, extra = divmod(n, chunks_used)
        sizes = [base + 1 if i < extra else base
                 for i in range(chunks_used)]
        tasks = []
        start = 0
        for size in sizes:
            tasks.append((op, [float(v)
                               for v in flat[start:start + size]]))
            start += size
        bytes_sent = sum(len(pickle.dumps(task)) for task in tasks)
        used_processes = 1
        try:
            with ProcessPoolExecutor(
                    max_workers=chunks_used) as pool:
                pieces = list(pool.map(_apply_chunk, tasks))
        except Exception:
            used_processes = 0
            pieces = [_apply_chunk(task) for task in tasks]
        y = np.array([v for piece in pieces for v in piece],
                     dtype=float).reshape(x.shape)
        worker_of = np.zeros((1, n))
        start = 0
        for idx, size in enumerate(sizes):
            worker_of[0, start:start + size] = idx + 1
            start += size
        fields = ["n", "workers", "chunksUsed", "chunkSizes",
                  "workerOf", "bytesSent", "usedProcesses", "op"]
        row = {
            "n": num(n),
            "workers": num(workers),
            "chunksUsed": num(chunks_used),
            "chunkSizes": np.array([sizes], dtype=float),
            "workerOf": worker_of,
            "bytesSent": num(bytes_sent),
            "usedProcesses": num(used_processes),
            "op": CellArray([[op]]),
        }
        info = StructArray(fields, [[row]])
        return multi_out(it, [y, info])

    return {
        "processpoolmap": (
            processpoolmap,
            "[y, info] = processpoolmap(x, workers, op)\n"
            "نگاشت موازی عملیات اسکالر op بر بردار x با استخر "
            "فرایند واقعی: هر تکهٔ متوازن pickle و به فرایند کارگر "
            "فرستاده می‌شود (حافظهٔ مشترک و GIL در کار نیست) و "
            "نتیجه‌ها به ترتیب ورودی بازمی‌گردند. op یکی از square "
            "(پیش‌فرض) cube sqrt exp sin cos log1p reciprocal abs "
            "است؛ info شمار دقیق بایت‌های pickle تکه‌های ارسالی "
            "(bytesSent) و به‌کاررفتن فرایندها (usedProcesses) را "
            "دارد.\n"
            "مثال: [y, info] = processpoolmap([1 2 3 4], 2, 'cube')",
            (-1, 2), "جعبه‌ابزار مهندسی صنایع"),
    }
