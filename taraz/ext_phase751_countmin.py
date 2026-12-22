"""Phase 751: Count-Min Sketch (countmin).

Cormode-Muthukrishnan sketch: depth rows of width counters; an
item increments one counter per row and its estimate is the row
minimum, so estimates never under-count and over-count by at most
epsilon*N with probability 1-delta, where epsilon = e/width and
delta = exp(-depth).  Conservative update (only counters at the
current minimum are incremented) is available and strictly reduces
over-estimation on skewed streams.  Hashing is splitmix64 on
(item, row, seed), deterministic.
"""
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
            raise EvalError(f"countmin: {what} عدد صحیح است") \
                from None
        if x != int(x) or not lo <= x <= hi:
            raise EvalError(f"countmin: {what} میان {lo} و {hi} است")
        return int(x)

    def countmin(it, a):
        if len(a) not in (1, 2, 3, 4, 5):
            raise EvalError("countmin جریان شناسه‌ها، پهنا، ژرفا، بذر "
                            "و روش به‌روزرسانی می‌خواهد: out = "
                            "countmin([1 2 2 3], 64, 5, 1, "
                            "'conservative')")
        try:
            arr = np.asarray(H["as_array"](a[0]), dtype=float)
        except Exception:
            raise EvalError("countmin: جریان بردار شناسه‌های عددی "
                            "است") from None
        stream = [float(x) for x in arr.ravel(order="F")]
        if not stream:
            raise EvalError("countmin: جریان تهی است")
        if len(stream) > 200000:
            raise EvalError("countmin: بیش از 200000 عنصر پذیرفته "
                            "نمی‌شود")
        if any(x != int(x) or x < 0 for x in stream):
            raise EvalError("countmin: شناسه‌ها عدد صحیح نامنفی‌اند")
        stream = [int(x) for x in stream]
        width = int_arg(a[1], "پهنا", 2, 100000) if len(a) >= 2 else 64
        depth = int_arg(a[2], "ژرفا", 1, 64) if len(a) >= 3 else 5
        seed = int_arg(a[3], "بذر", 0, 2 ** 31) if len(a) >= 4 else 1
        mode = "standard"
        if len(a) == 5:
            t = H["text_of"](a[4])
            if t is None or t.strip().lower() not in (
                    "standard", "conservative"):
                raise EvalError("countmin: روش یکی از 'standard' و "
                                "'conservative' است")
            mode = t.strip().lower()

        def bucket(item, r):
            h = _splitmix((item * 0xD6E8FEB86659FD93)
                          ^ (r * 0xA0761D6478BD642F) ^ seed)
            return h % width

        counters = [[0] * width for _ in range(depth)]
        for item in stream:
            cells = [(r, bucket(item, r)) for r in range(depth)]
            if mode == "conservative":
                cur = min(counters[r][c] for r, c in cells)
                for r, c in cells:
                    if counters[r][c] == cur:
                        counters[r][c] += 1
            else:
                for r, c in cells:
                    counters[r][c] += 1

        items = sorted(set(stream))
        estimates = [min(counters[r][bucket(item, r)]
                         for r in range(depth)) for item in items]
        n = len(stream)
        import math
        eps = math.e / width
        delta = math.exp(-depth)
        heavy = [items[i] for i, e in enumerate(estimates)
                 if e > 0.1 * n]
        fields = ["items", "estimates", "heavyHitters",
                  "streamLength", "distinctItems", "width", "depth",
                  "epsilon", "delta", "errorBound", "updateMode",
                  "sketchCells"]
        row = {
            "items": rowvec(items),
            "estimates": rowvec(estimates),
            "heavyHitters": rowvec(heavy),
            "streamLength": num(n),
            "distinctItems": num(len(items)),
            "width": num(width),
            "depth": num(depth),
            "epsilon": num(eps),
            "delta": num(delta),
            "errorBound": num(eps * n),
            "updateMode": mode,
            "sketchCells": num(width * depth),
        }
        return StructArray(fields, [[row]])

    return {"countmin": (
        countmin,
        "out = countmin(stream, width, depth, seed, updateMode)\n"
        "طرح شمارش کمینهٔ Cormode-Muthukrishnan: هر شناسه در هر ردیف "
        "یک شمارنده را می‌افزاید و برآورد بسامد کمینهٔ ردیف‌هاست؛ "
        "پس هرگز کمتر از شمار واقعی برآورد نمی‌شود و بیش‌برآورد با "
        "احتمال دست‌کم 1-delta از epsilon*N بیشتر نیست که در آن "
        "epsilon = e/width و delta = exp(-depth). به‌روزرسانی "
        "محافظه‌کارانه ('conservative') فقط شمارنده‌های در کمینه را "
        "می‌افزاید و روی جریان‌های چوله بیش‌برآورد را کم می‌کند.\n"
        "مثال: out = countmin([1 2 2 3 2 1 2 4 2], 64, 5, 1, "
        "'conservative');",
        (-1, 1), "دادهٔ بزرگ و سامانه")}
