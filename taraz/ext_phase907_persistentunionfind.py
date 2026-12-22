"""Phase 907: persistent union-find (persistentunionfind).

Every union creates a new version (version 0 is n singletons,
version i is the state after the i-th union) and old versions
stay queryable forever.  Persistence is by versioned parent
pointers: each element keeps a history of (version, parent)
entries, find at a version follows the latest pointer not newer
than that version, and union by size keeps every find O(log n)
without path compression (compression would rewrite history).
"""


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]
    multi_out = H["multi_out"]
    StructArray = H["StructArray"]

    def num(x):
        return np.array([[float(x)]])

    def matrix(value, name, cols):
        if H["text_of"](value) is not None:
            raise EvalError(
                f"persistentunionfind: {name} ماتریس عددی است")
        arr = np.asarray(H["as_array"](value), dtype=float)
        if np.iscomplexobj(arr):
            if np.any(arr.imag != 0):
                raise EvalError(
                    f"persistentunionfind: {name} مختلط نیست")
            arr = arr.real
        if arr.ndim != 2 or arr.shape[1] != cols \
                or arr.shape[0] == 0:
            raise EvalError(
                f"persistentunionfind: {name} ماتریس {cols}ستونی "
                "ناتهی است")
        if not np.all(np.isfinite(arr)):
            raise EvalError(
                f"persistentunionfind: {name} متناهی است")
        return arr

    def persistentunionfind(it, a):
        if len(a) != 3:
            raise EvalError(
                "persistentunionfind سه ورودی می‌خواهد: "
                "[connected, info] = persistentunionfind(n, "
                "unions, queries)")
        if H["text_of"](a[0]) is not None:
            raise EvalError("persistentunionfind: n اسکالر است")
        n_arr = np.asarray(H["as_array"](a[0]), dtype=float)
        if n_arr.size != 1 or n_arr.ravel()[0] != int(n_arr.ravel()[0]) \
                or not 1 <= n_arr.ravel()[0] <= 1000000:
            raise EvalError(
                "persistentunionfind: n عدد صحیح مثبت است")
        n = int(n_arr.ravel()[0])
        unions = matrix(a[1], "unions", 2)
        queries = matrix(a[2], "queries", 3)
        if unions.shape[0] > 200000 or queries.shape[0] > 200000:
            raise EvalError(
                "persistentunionfind: ورودی بیش از اندازه است")
        m = unions.shape[0]
        for row in unions:
            if np.any(row != np.floor(row)) \
                    or np.any(row < 1) or np.any(row > n):
                raise EvalError(
                    "persistentunionfind: هر سطر unions دو عنصر "
                    "میان ۱ تا n است")
        for row in queries:
            if np.any(row != np.floor(row)) \
                    or not 0 <= row[0] <= m \
                    or np.any(row[1:] < 1) or np.any(row[1:] > n):
                raise EvalError(
                    "persistentunionfind: هر سطر queries به صورت "
                    "[نسخه a b] با نسخه میان ۰ تا شمار اجتماع‌هاست")

        # Versioned pointers, 0-based elements internally.
        parent_hist = [[(0, i)] for i in range(n)]
        size_hist = [[(0, 1)] for _ in range(n)]

        def latest(hist, version):
            # Binary search the (version, value) history.
            lo, hi = 0, len(hist)
            while lo < hi:
                mid = (lo + hi) // 2
                if hist[mid][0] <= version:
                    lo = mid + 1
                else:
                    hi = mid
            return hist[lo - 1][1]

        def find(version, x):
            while True:
                p = latest(parent_hist[x], version)
                if p == x:
                    return x
                x = p

        components = [n]
        count = n
        for i, row in enumerate(unions, start=1):
            ra = find(i - 1, int(row[0]) - 1)
            rb = find(i - 1, int(row[1]) - 1)
            if ra != rb:
                sa = latest(size_hist[ra], i - 1)
                sb = latest(size_hist[rb], i - 1)
                if sa < sb:
                    ra, rb, sa, sb = rb, ra, sb, sa
                parent_hist[rb].append((i, ra))
                size_hist[ra].append((i, sa + sb))
                count -= 1
            components.append(count)

        connected = []
        for row in queries:
            version = int(row[0])
            connected.append(
                1.0 if find(version, int(row[1]) - 1)
                == find(version, int(row[2]) - 1) else 0.0)
        fields = ["components", "nVersions", "n"]
        info_row = {
            "components": np.array([components], dtype=float),
            "nVersions": num(m + 1),
            "n": num(n),
        }
        info = StructArray(fields, [[info_row]])
        return multi_out(
            it, [np.array([connected], dtype=float), info])

    return {
        "persistentunionfind": (
            persistentunionfind,
            "[connected, info] = persistentunionfind(n, unions, "
            "queries)\n"
            "اجتماع-یافت ماندگار: هر اجتماع نسخهٔ تازه‌ای می‌سازد "
            "(نسخهٔ صفر n تک‌عضو و نسخهٔ i پس از iاُمین اجتماع) و "
            "نسخه‌های کهنه برای همیشه پرسش‌پذیر می‌مانند. ماندگاری با "
            "اشاره‌گر والد نسخه‌دار است و اجتماع بر پایهٔ اندازه، "
            "یافتن را بدون فشردن مسیر لگاریتمی نگه می‌دارد. هر سطر "
            "queries به صورت [نسخه a b] است و info شمار مؤلفه‌ها در "
            "هر نسخه را دارد.\n"
            "مثال: [connected, info] = persistentunionfind(5, "
            "[1 2; 3 4; 2 3], [0 1 2; 3 1 4; 3 1 5])",
            (-1, 2), "دادهٔ بزرگ و سامانه"),
    }
