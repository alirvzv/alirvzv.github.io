"""Phase 746: MapReduce with combiner and shuffle (mapreduce).

Records (key, value) are split into input splits, mapped, combined
locally per split (the combiner pre-aggregates, exactly as Hadoop),
shuffled to reducers by a stable hash of the key, then reduced.
Reducers therefore receive each key exactly once after combining,
and the shuffle pair count shows what the combiner saved.  The
aggregation must be associative and commutative for the combiner to
be sound; 'mean' is carried as (sum, count) pairs through map and
combine, never as a naive average of averages.
"""
import hashlib
from collections import defaultdict


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]
    StructArray = H["StructArray"]
    CellArray = H["CellArray"]

    def num(x):
        return np.array([[float(x)]])

    def rowvec(xs):
        return np.array([list(xs)], dtype=float) if xs else \
            np.empty((1, 0))

    def keys_of(v):
        if isinstance(v, CellArray):
            items = [v.data[i][j] for i in range(len(v.data))
                     for j in range(len(v.data[0]))] if v.data else []
            out = []
            for it in items:
                t = H["text_of"](it)
                if t is None:
                    raise EvalError("mapreduce: هر کلید باید رشته باشد")
                out.append(t)
            return out
        t = H["text_of"](v)
        if t is not None:
            return [t]
        raise EvalError("mapreduce: کلیدها آرایهٔ سلولی رشته‌ها هستند: "
                        "{'a', 'b', 'a'}")

    def vals_of(v, n):
        try:
            arr = np.asarray(H["as_array"](v), dtype=float)
        except Exception:
            raise EvalError("mapreduce: مقادیر بردار عددی‌اند") from None
        flat = arr.ravel(order="F")
        if flat.size != n:
            raise EvalError("mapreduce: شمار کلیدها و مقادیر برابر است")
        if not np.all(np.isfinite(flat)):
            raise EvalError("mapreduce: مقادیر باید متناهی باشند")
        return [float(x) for x in flat]

    OPS = ("sum", "count", "mean", "min", "max", "prod")

    def combine(op, acc, val):
        # acc is [aggregate, count]; mean keeps the raw sum.
        if acc is None:
            return [val, 1]
        if op in ("sum", "mean", "count"):
            acc[0] += val
        elif op == "min":
            acc[0] = min(acc[0], val)
        elif op == "max":
            acc[0] = max(acc[0], val)
        elif op == "prod":
            acc[0] *= val
        acc[1] += 1
        return acc

    def finish(op, acc):
        if op == "count":
            return float(acc[1])
        if op == "mean":
            return acc[0] / acc[1]
        return acc[0]

    def mapreduce(it, a):
        if len(a) not in (2, 3, 4):
            raise EvalError("mapreduce کلید، مقدار، عمل و شمار کاهنده "
                            "می‌خواهد: out = mapreduce({'a','b','a'}, "
                            "[1 2 3], 'sum', 2)")
        keys = keys_of(a[0])
        if not keys:
            raise EvalError("mapreduce: دست‌کم یک رکورد لازم است")
        if len(keys) > 100000:
            raise EvalError("mapreduce: بیش از 100000 رکورد پذیرفته "
                            "نمی‌شود")
        vals = vals_of(a[1], len(keys))
        op = "sum"
        if len(a) >= 3:
            t = H["text_of"](a[2])
            if t is None or t.strip().lower() not in OPS:
                raise EvalError("mapreduce: عمل یکی از 'sum' و 'count' "
                                "و 'mean' و 'min' و 'max' و 'prod' است")
            op = t.strip().lower()
        n_red = 2
        if len(a) == 4:
            try:
                n_red = float(H["scalar"](a[3]))
            except EvalError:
                raise EvalError("mapreduce: شمار کاهنده عدد صحیح "
                                "مثبت است") from None
            if n_red != int(n_red) or not 1 <= n_red <= 1024:
                raise EvalError("mapreduce: شمار کاهنده میان 1 و "
                                "1024 است")
            n_red = int(n_red)

        # Input splits: one mapper per reducer-sized chunk of the
        # input (at least one), contiguous like HDFS blocks.
        n_map = max(1, min(n_red, len(keys)))
        split = -(-len(keys) // n_map)
        map_pairs = len(keys)
        shuffled = defaultdict(list)   # reducer -> [(key, acc)]
        shuffle_pairs = 0
        for m in range(n_map):
            local = {}
            for k, v in zip(keys[m * split:(m + 1) * split],
                            vals[m * split:(m + 1) * split]):
                local[k] = combine(op, local.get(k), v)
            for k, acc in local.items():
                h = int.from_bytes(
                    hashlib.sha256(k.encode("utf-8")).digest()[:8],
                    "big")
                shuffled[h % n_red].append((k, acc))
                shuffle_pairs += 1

        reduced = {}
        counts = {}
        reducer_of = {}
        for r, pairs in shuffled.items():
            grouped = {}
            for k, acc in pairs:
                if k in grouped:
                    g = grouped[k]
                    merged = combine(op, [g[0], 0], acc[0]) \
                        if op != "count" else [g[0] + acc[0], 0]
                    merged[1] = g[1] + acc[1]
                    grouped[k] = merged
                else:
                    grouped[k] = list(acc)
            for k, acc in grouped.items():
                reduced[k] = finish(op, acc)
                counts[k] = acc[1]
                reducer_of[k] = r + 1

        out_keys = sorted(reduced)
        fields = ["keys", "values", "counts", "reducers", "operation",
                  "mapPairs", "shufflePairs", "combinerSaved",
                  "nMappers", "nReducers"]
        row = {
            "keys": CellArray([[k for k in out_keys]]),
            "values": rowvec([reduced[k] for k in out_keys]),
            "counts": rowvec([counts[k] for k in out_keys]),
            "reducers": rowvec([reducer_of[k] for k in out_keys]),
            "operation": op,
            "mapPairs": num(map_pairs),
            "shufflePairs": num(shuffle_pairs),
            "combinerSaved": num(map_pairs - shuffle_pairs),
            "nMappers": num(n_map),
            "nReducers": num(n_red),
        }
        return StructArray(fields, [[row]])

    return {"mapreduce": (
        mapreduce,
        "out = mapreduce(keys, values, operation, nReducers)\n"
        "نگاشت‌کاهش به سبک Hadoop: رکوردها در شکاف‌های ورودی نگاشت، "
        "در هر نگاشت‌گر با ترکیب‌گر (combiner) پیش‌تجمیع، با هش پایدار "
        "کلید به کاهنده‌ها شافل و سپس کاهش می‌یابند؛ عمل یکی از sum و "
        "count و mean و min و max و prod است و mean در سراسر مسیر "
        "به صورت (مجموع، شمار) حمل می‌شود، نه میانگینِ میانگین‌ها. "
        "خروجی کلیدهای مرتب، مقادیر، شمار هر کلید، کاهندهٔ هر کلید و "
        "شمار جفت‌های نگاشت و شافل را دارد تا صرفهٔ ترکیب‌گر دیده شود.\n"
        "مثال: out = mapreduce({'a', 'b', 'a', 'c', 'b', 'a'}, "
        "[1 2 3 4 5 6], 'sum', 2);",
        (-1, 1), "دادهٔ بزرگ و سامانه")}
