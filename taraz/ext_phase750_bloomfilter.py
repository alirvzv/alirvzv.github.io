"""Phase 750: Bloom filter (bloomfilter).

Optimal sizing from capacity n and target false-positive rate p:
m = -n ln p / (ln 2)^2 bits and k = (m/n) ln 2 hash functions,
realised by double hashing (Kirsch-Mitzenmacher) over one SHA-256:
h_i = h1 + i*h2 mod m.  Actions: 'build' items with optional p,
'query' a built filter (the struct round-trips), and 'union' /
'intersect' of two filters with identical m and k.  Membership
has no false negatives; the reported theoretical rate uses the
actual fill: (1 - exp(-kn/m))^k.
"""
import hashlib
import math


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]
    StructArray = H["StructArray"]
    CellArray = H["CellArray"]

    def num(x):
        return np.array([[float(x)]])

    def items_of(v):
        if isinstance(v, CellArray):
            items = [v.data[i][j] for i in range(len(v.data))
                     for j in range(len(v.data[0]))] if v.data else []
            out = []
            for it in items:
                t = H["text_of"](it)
                if t is None:
                    raise EvalError("bloomfilter: هر عنصر باید رشته "
                                    "باشد")
                out.append(t)
            return out
        t = H["text_of"](v)
        if t is not None:
            return [t]
        try:
            arr = np.asarray(H["as_array"](v), dtype=float)
        except Exception:
            raise EvalError("bloomfilter: عناصر آرایهٔ سلولی "
                            "رشته‌ها یا بردار عددی‌اند") from None
        return [repr(float(x)) for x in arr.ravel(order="F")]

    def positions(item, m, k):
        d = hashlib.sha256(item.encode("utf-8")).digest()
        h1 = int.from_bytes(d[:8], "big")
        h2 = int.from_bytes(d[8:16], "big") | 1
        return [(h1 + i * h2) % m for i in range(k)]

    def pack(bits, n, p, k):
        m = len(bits)
        filled = sum(bits)
        theo = (1 - math.exp(-k * n / m)) ** k if n else 0.0
        fields = ["bits", "m", "k", "n", "targetFp", "fillRatio",
                  "theoreticalFp", "bitsPerItem"]
        row = {
            "bits": np.array([list(map(float, bits))]),
            "m": num(m), "k": num(k), "n": num(n),
            "targetFp": num(p), "fillRatio": num(filled / m),
            "theoreticalFp": num(theo),
            "bitsPerItem": num(m / max(n, 1)),
        }
        return StructArray(fields, [[row]])

    def unpack(v):
        if not isinstance(v, StructArray) or not v.data \
                or not v.data[0]:
            raise EvalError("bloomfilter: فیلتر ساخته‌شده با "
                            "'build' لازم است")
        row = v.data[0][0]
        try:
            bits = [int(x) for x in
                    np.asarray(row["bits"], dtype=float).ravel()]
            k = int(float(np.asarray(row["k"]).ravel()[0]))
            n = int(float(np.asarray(row["n"]).ravel()[0]))
            p = float(np.asarray(row["targetFp"]).ravel()[0])
        except Exception:
            raise EvalError("bloomfilter: ساختار فیلتر ناقص است") \
                from None
        if not bits or k < 1:
            raise EvalError("bloomfilter: ساختار فیلتر ناقص است")
        return bits, k, n, p

    def bloomfilter(it, a):
        if not a:
            raise EvalError("bloomfilter عمل می‌خواهد: bf = "
                            "bloomfilter('build', {'a', 'b'}, 0.01)")
        t = H["text_of"](a[0])
        if t is None:
            raise EvalError("bloomfilter: عمل رشته است: 'build' یا "
                            "'query' یا 'union' یا 'intersect'")
        action = t.strip().lower()
        if action == "build":
            if len(a) not in (2, 3):
                raise EvalError("bloomfilter: build عناصر و نرخ "
                                "مثبت کاذب هدف می‌خواهد")
            items = items_of(a[1])
            if not items:
                raise EvalError("bloomfilter: دست‌کم یک عنصر لازم است")
            if len(items) > 100000:
                raise EvalError("bloomfilter: بیش از 100000 عنصر "
                                "پذیرفته نمی‌شود")
            p = 0.01
            if len(a) == 3:
                try:
                    p = float(H["scalar"](a[2]))
                except EvalError:
                    raise EvalError("bloomfilter: نرخ مثبت کاذب عدد "
                                    "اسکالر است") from None
            if not 0 < p < 1:
                raise EvalError("bloomfilter: نرخ مثبت کاذب میان "
                                "صفر و یک است")
            n = len(set(items))
            m = max(8, math.ceil(-n * math.log(p)
                                 / (math.log(2) ** 2)))
            k = max(1, round((m / n) * math.log(2)))
            bits = [0] * m
            for item in set(items):
                for pos in positions(item, m, k):
                    bits[pos] = 1
            return pack(bits, n, p, k)
        if action == "query":
            if len(a) != 3:
                raise EvalError("bloomfilter: query فیلتر و عناصر "
                                "پرسش می‌خواهد")
            bits, k, n, p = unpack(a[1])
            queries = items_of(a[2])
            m = len(bits)
            hits = [all(bits[pos] for pos in positions(q, m, k))
                    for q in queries]
            return np.array([hits], dtype=bool) if hits else \
                np.empty((1, 0), dtype=bool)
        if action in ("union", "intersect"):
            if len(a) != 3:
                raise EvalError(f"bloomfilter: {action} دو فیلتر "
                                "می‌خواهد")
            b1, k1, n1, p1 = unpack(a[1])
            b2, k2, n2, p2 = unpack(a[2])
            if len(b1) != len(b2) or k1 != k2:
                raise EvalError("bloomfilter: اجتماع و اشتراک فقط "
                                "میان فیلترهای هم‌اندازه و هم-k "
                                "ممکن است")
            if action == "union":
                bits = [x | y for x, y in zip(b1, b2)]
                return pack(bits, n1 + n2, p1, k1)
            bits = [x & y for x, y in zip(b1, b2)]
            return pack(bits, min(n1, n2), p1, k1)
        raise EvalError("bloomfilter: عمل یکی از 'build' و 'query' "
                        "و 'union' و 'intersect' است")

    return {"bloomfilter": (
        bloomfilter,
        "bf = bloomfilter('build', items, fpRate) / hits = "
        "bloomfilter('query', bf, queries)\n"
        "فیلتر بلوم با اندازه‌گذاری بهینه: از ظرفیت و نرخ مثبت کاذب "
        "هدف، m = -n ln p/(ln2)^2 بیت و k = (m/n) ln2 تابع هش با "
        "هش دوگانهٔ Kirsch-Mitzenmacher روی SHA-256 ساخته می‌شود. "
        "عضویت منفی کاذب ندارد و مثبت کاذب با نرخ نظریِ گزارش‌شده "
        "(از پرشدگی واقعی) رخ می‌دهد؛ اجتماع و اشتراک دو فیلتر "
        "هم‌اندازه و هم-k نیز پشتیبانی می‌شود.\n"
        "مثال: bf = bloomfilter('build', {'apple', 'banana', "
        "'cherry'}, 0.01); hits = bloomfilter('query', bf, "
        "{'banana', 'grape'});",
        (-1, 1), "دادهٔ بزرگ و سامانه")}
