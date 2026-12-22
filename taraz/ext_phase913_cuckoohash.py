"""Phase 913: cuckoo hashing (cuckoohash).

Two tables, two hash functions (h1 = key mod m, h2 = (key div m)
mod m): every key lives in exactly one of its two candidate
slots, so lookup checks two places and never probes.  Insertion
kicks the occupant out to its other home, which may kick again;
if the kick chain runs too long (a cycle), both tables double
and everything is reinserted.  info shows both tables (NaN for
empty), total kicks and rehashes.
"""


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]
    multi_out = H["multi_out"]
    StructArray = H["StructArray"]

    def num(x):
        return np.array([[float(x)]])

    def int_vector(value, name):
        if H["text_of"](value) is not None:
            raise EvalError(f"cuckoohash: {name} بردار عدد صحیح است")
        arr = np.asarray(H["as_array"](value), dtype=float)
        if np.iscomplexobj(arr):
            if np.any(arr.imag != 0):
                raise EvalError(f"cuckoohash: {name} مختلط نیست")
            arr = arr.real
        if arr.ndim != 2 or min(arr.shape) != 1 or arr.size == 0:
            raise EvalError(f"cuckoohash: {name} بردار ناتهی است")
        arr = arr.ravel()
        if not np.all(np.isfinite(arr)) \
                or np.any(arr != np.floor(arr)) \
                or np.any(arr < 0) or np.any(arr > 2 ** 53):
            raise EvalError(
                f"cuckoohash: {name} عددهای صحیح نامنفی است")
        return [int(v) for v in arr]

    def cuckoohash(it, a):
        if not 2 <= len(a) <= 3:
            raise EvalError(
                "cuckoohash دو یا سه ورودی می‌خواهد: "
                "[found, info] = cuckoohash(keys, queries, capacity)")
        keys = int_vector(a[0], "keys")
        queries = int_vector(a[1], "queries")
        if len(keys) > 200000 or len(queries) > 200000:
            raise EvalError("cuckoohash: ورودی بیش از اندازه است")
        unique_keys = []
        seen = set()
        for key in keys:
            if key not in seen:
                seen.add(key)
                unique_keys.append(key)
        capacity = 4
        while capacity < len(unique_keys):
            capacity *= 2
        if len(a) == 3:
            raw = int_vector(a[2], "capacity")
            if len(raw) != 1 or not 2 <= raw[0] <= 4000000:
                raise EvalError(
                    "cuckoohash: capacity اندازهٔ هر جدول و دست‌کم "
                    "۲ است")
            capacity = raw[0]

        rehashes = 0

        def build(m, items):
            tables = [[None] * m, [None] * m]
            displaced = 0

            def homes(key):
                return key % m, (key // m) % m

            for key in items:
                cur = key
                table_idx = 0
                for _ in range(4 * m + 16):
                    slot = homes(cur)[table_idx]
                    if tables[table_idx][slot] is None:
                        tables[table_idx][slot] = cur
                        break
                    tables[table_idx][slot], cur = \
                        cur, tables[table_idx][slot]
                    displaced += 1
                    table_idx = 1 - table_idx
                else:
                    return None
            return tables, displaced

        built = build(capacity, unique_keys)
        while built is None:
            capacity *= 2
            rehashes += 1
            if capacity > 8000000:
                raise EvalError(
                    "cuckoohash: جدول به اندازهٔ کافی بزرگ نشد")
            built = build(capacity, unique_keys)
        tables, kicks = built

        found = []
        for q in queries:
            hit = tables[0][q % capacity] == q or \
                tables[1][(q // capacity) % capacity] == q
            found.append(1.0 if hit else 0.0)
        fields = ["table1", "table2", "capacity", "loadFactor",
                  "kicks", "rehashes", "nKeys", "nDuplicates"]
        row = {
            "table1": np.array(
                [[float(v) if v is not None else np.nan
                  for v in tables[0]]]),
            "table2": np.array(
                [[float(v) if v is not None else np.nan
                  for v in tables[1]]]),
            "capacity": num(capacity),
            "loadFactor": num(len(unique_keys) / (2 * capacity)),
            "kicks": num(kicks),
            "rehashes": num(rehashes),
            "nKeys": num(len(unique_keys)),
            "nDuplicates": num(len(keys) - len(unique_keys)),
        }
        info = StructArray(fields, [[row]])
        return multi_out(
            it, [np.array([found], dtype=float), info])

    return {
        "cuckoohash": (
            cuckoohash,
            "[found, info] = cuckoohash(keys, queries, capacity)\n"
            "درهم‌سازی کوکو: دو جدول و دو تابع درهم (h1 = key mod m "
            "و h2 = (key div m) mod m) و هر کلید دقیقاً در یکی از دو "
            "خانهٔ نامزدش می‌نشیند، پس جست‌وجو فقط دو جا را می‌بیند و "
            "هرگز نمی‌کاود. درج ساکن خانه را به خانهٔ دیگرش می‌راند و "
            "زنجیرهٔ راندن اگر به چرخه برسد هر دو جدول دوبرابر و همه "
            "از نو درج می‌شوند. info هر دو جدول (NaN خانهٔ خالی)، "
            "شمار راندن‌ها و بازدرهم‌سازی‌ها را دارد.\n"
            "مثال: [found, info] = cuckoohash([1 9 17], [9 2 17], 8)",
            (-1, 2), "دادهٔ بزرگ و سامانه"),
    }
