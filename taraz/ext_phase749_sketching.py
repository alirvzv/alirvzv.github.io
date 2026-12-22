"""Phase 749: data sketching - Count Sketch + AMS (sketching).

A stream of item ids is summarised in a width x depth Count Sketch:
each row hashes an item to a bucket with an independent sign, and
the frequency estimate is the median of sign*counter over rows,
which is unbiased with error O(||f||_2 / sqrt(width)).  In parallel
an AMS sketch (random +/-1 per item) estimates the second frequency
moment F2 = sum f_i^2 as the mean of squared counters.  Hashing is
splitmix64 on (item, row, seed), fully deterministic.  Heavy
hitters are items whose estimate exceeds a threshold fraction of
the stream length.
"""
import statistics

_MASK = (1 << 64) - 1


def _splitmix(x):
    x = (x + 0x9E3779B97F4A7C15) & _MASK
    x = ((x ^ (x >> 30)) * 0xBF58476D1CE4E5B9) & _MASK
    x = ((x ^ (x >> 27)) * 0x94D049BB133111EB) & _MASK
    return x ^ (x >> 31)


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]
    StructArray = H["StructArray"]

    def num(x):
        return np.array([[float(x)]])

    def rowvec(xs):
        return np.array([list(xs)], dtype=float) if xs else \
            np.empty((1, 0))

    def int_arg(v, what, lo, hi):
        try:
            x = float(H["scalar"](v))
        except EvalError:
            raise EvalError(f"sketching: {what} عدد صحیح است") \
                from None
        if x != int(x) or not lo <= x <= hi:
            raise EvalError(f"sketching: {what} میان {lo} و {hi} است")
        return int(x)

    def sketching(it, a):
        if len(a) not in (1, 2, 3, 4):
            raise EvalError("sketching جریان شناسه‌ها، پهنا، ژرفا و "
                            "بذر می‌خواهد: out = sketching([1 2 2 3 "
                            "2], 64, 5, 1)")
        try:
            arr = np.asarray(H["as_array"](a[0]), dtype=float)
        except Exception:
            raise EvalError("sketching: جریان بردار شناسه‌های عددی "
                            "است") from None
        stream = [float(x) for x in arr.ravel(order="F")]
        if not stream:
            raise EvalError("sketching: جریان تهی است")
        if len(stream) > 200000:
            raise EvalError("sketching: بیش از 200000 عنصر پذیرفته "
                            "نمی‌شود")
        if any(x != int(x) or x < 0 for x in stream):
            raise EvalError("sketching: شناسه‌ها عدد صحیح نامنفی‌اند")
        stream = [int(x) for x in stream]
        width = int_arg(a[1], "پهنا", 2, 100000) if len(a) >= 2 else 64
        depth = int_arg(a[2], "ژرفا", 1, 64) if len(a) >= 3 else 5
        seed = int_arg(a[3], "بذر", 0, 2 ** 31) if len(a) >= 4 else 1

        counters = [[0] * width for _ in range(depth)]
        ams = [0] * depth
        for item in stream:
            for r in range(depth):
                h = _splitmix((item * 0xD6E8FEB86659FD93)
                              ^ (r * 0xA0761D6478BD642F) ^ seed)
                bucket = h % width
                sign = 1 if (h >> 63) == 0 else -1
                counters[r][bucket] += sign
                h2 = _splitmix(h ^ 0xE7037ED1A0B428DB)
                ams[r] += 1 if (h2 >> 63) == 0 else -1

        items = sorted(set(stream))
        estimates = []
        for item in items:
            per_row = []
            for r in range(depth):
                h = _splitmix((item * 0xD6E8FEB86659FD93)
                              ^ (r * 0xA0761D6478BD642F) ^ seed)
                sign = 1 if (h >> 63) == 0 else -1
                per_row.append(sign * counters[r][h % width])
            estimates.append(float(statistics.median(per_row)))

        f2_est = sum(c * c for c in ams) / depth
        n = len(stream)
        threshold = 0.1 * n
        heavy = [items[i] for i, e in enumerate(estimates)
                 if e > threshold]
        heavy_est = [estimates[i] for i, e in enumerate(estimates)
                     if e > threshold]
        fields = ["items", "estimates", "heavyHitters",
                  "heavyEstimates", "f2Estimate", "streamLength",
                  "distinctItems", "width", "depth",
                  "errorScale", "sketchCells"]
        row = {
            "items": rowvec(items),
            "estimates": rowvec(estimates),
            "heavyHitters": rowvec(heavy),
            "heavyEstimates": rowvec(heavy_est),
            "f2Estimate": num(f2_est),
            "streamLength": num(n),
            "distinctItems": num(len(items)),
            "width": num(width),
            "depth": num(depth),
            # Standard error scale of one estimate: ||f||2/sqrt(w),
            # with ||f||2 estimated from the AMS sketch itself.
            "errorScale": num((max(f2_est, 0.0) ** 0.5)
                              / (width ** 0.5)),
            "sketchCells": num(width * depth),
        }
        return StructArray(fields, [[row]])

    return {"sketching": (
        sketching,
        "out = sketching(stream, width, depth, seed)\n"
        "طرح‌نگاری داده با Count Sketch و AMS: هر ردیف شناسه را با "
        "علامت مستقل به سطلی هش می‌کند و برآورد بسامد، میانهٔ "
        "علامت×شمارنده روی ردیف‌هاست (نااریب، با خطای مرتبهٔ "
        "||f||/sqrt(width))؛ هم‌زمان طرح AMS گشتاور دوم بسامد "
        "F2 = sum f_i^2 را از میانگین مربع شمارنده‌های ‎±1‎ برآورد "
        "می‌کند. خروجی برآورد هر شناسه، سنگین‌وزن‌ها (برآورد بیش از "
        "یک‌دهم طول جریان)، برآورد F2 و مقیاس خطا را دارد و هش "
        "splitmix64 با بذر داده‌شده کاملاً قطعی است.\n"
        "مثال: out = sketching([1 2 2 3 2 1 2 4 2], 64, 7, 1);",
        (-1, 1), "دادهٔ بزرگ و سامانه")}
