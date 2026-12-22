"""Phase 908: persistent vector (persistentvector).

The array lives in a binary trie; a point update copies only the
root-to-leaf path (path copying) and returns a new version root,
so every earlier version stays intact and queryable, and each
update costs O(log n) fresh nodes instead of an O(n) copy.  An
update names the version it branches from, so versions form a
tree, not just a line.  info.nodesCreated counts the copied path
nodes, proving the sharing.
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
                f"persistentvector: {name} ماتریس عددی است")
        arr = np.asarray(H["as_array"](value), dtype=float)
        if np.iscomplexobj(arr):
            if np.any(arr.imag != 0):
                raise EvalError(
                    f"persistentvector: {name} مختلط نیست")
            arr = arr.real
        if arr.ndim != 2 or arr.shape[1] != cols \
                or arr.shape[0] == 0:
            raise EvalError(
                f"persistentvector: {name} ماتریس {cols}ستونی "
                "ناتهی است")
        if not np.all(np.isfinite(arr)):
            raise EvalError(f"persistentvector: {name} متناهی است")
        return arr

    def persistentvector(it, a):
        if len(a) != 3:
            raise EvalError(
                "persistentvector سه ورودی می‌خواهد: "
                "[values, info] = persistentvector(x, updates, "
                "queries)")
        if H["text_of"](a[0]) is not None:
            raise EvalError("persistentvector: x بردار عددی است")
        x = np.asarray(H["as_array"](a[0]), dtype=float)
        if np.iscomplexobj(x):
            if np.any(x.imag != 0):
                raise EvalError("persistentvector: x مختلط نیست")
            x = x.real
        if x.ndim != 2 or min(x.shape) != 1 or x.size == 0:
            raise EvalError("persistentvector: x بردار ناتهی است")
        x = x.ravel()
        if not np.all(np.isfinite(x)):
            raise EvalError("persistentvector: x متناهی است")
        updates = matrix(a[1], "updates", 3)
        queries = matrix(a[2], "queries", 2)
        n = x.size
        if n > 1000000 or updates.shape[0] > 200000 \
                or queries.shape[0] > 200000:
            raise EvalError(
                "persistentvector: ورودی بیش از اندازه است")
        m = updates.shape[0]
        for i, row in enumerate(updates, start=1):
            if row[0] != int(row[0]) or not 0 <= row[0] < i \
                    or row[1] != int(row[1]) \
                    or not 1 <= row[1] <= n:
                raise EvalError(
                    "persistentvector: هر سطر updates به صورت "
                    "[نسخهٔ پایه اندیس مقدار] است و نسخهٔ پایه "
                    "پیش‌تر ساخته شده است")
        for row in queries:
            if row[0] != int(row[0]) or not 0 <= row[0] <= m \
                    or row[1] != int(row[1]) \
                    or not 1 <= row[1] <= n:
                raise EvalError(
                    "persistentvector: هر سطر queries به صورت "
                    "[نسخه اندیس] است")

        # Binary trie over [0, n): node = (left, right) or a float
        # leaf.  Tuples are immutable, so sharing is structural.
        def build(lo, hi):
            if hi - lo == 1:
                return float(x[lo])
            mid = (lo + hi) // 2
            return (build(lo, mid), build(mid, hi))

        def update(node, lo, hi, idx, value):
            if hi - lo == 1:
                return value, 1
            mid = (lo + hi) // 2
            if idx < mid:
                child, made = update(node[0], lo, mid, idx, value)
                return (child, node[1]), made + 1
            child, made = update(node[1], mid, hi, idx, value)
            return (node[0], child), made + 1

        def get(node, lo, hi, idx):
            while hi - lo > 1:
                mid = (lo + hi) // 2
                if idx < mid:
                    node, hi = node[0], mid
                else:
                    node, lo = node[1], mid
            return node

        roots = [build(0, n)]
        nodes_created = 0
        for row in updates:
            base = roots[int(row[0])]
            root, made = update(base, 0, n, int(row[1]) - 1,
                                float(row[2]))
            roots.append(root)
            nodes_created += made
        values = [get(roots[int(row[0])], 0, n, int(row[1]) - 1)
                  for row in queries]
        # Latest version materialised, for a quick sanity view.
        latest = [get(roots[-1], 0, n, i) for i in range(n)]
        fields = ["latest", "nVersions", "nodesCreated", "n"]
        info_row = {
            "latest": np.array([latest], dtype=float),
            "nVersions": num(m + 1),
            "nodesCreated": num(nodes_created),
            "n": num(n),
        }
        info = StructArray(fields, [[info_row]])
        return multi_out(
            it, [np.array([values], dtype=float), info])

    return {
        "persistentvector": (
            persistentvector,
            "[values, info] = persistentvector(x, updates, queries)\n"
            "بردار ماندگار: آرایه در درخت دودویی می‌نشیند و هر "
            "به‌روزرسانی نقطه‌ای فقط مسیر ریشه تا برگ را رونوشت "
            "می‌گیرد (رونوشت مسیر)، پس هر نسخهٔ پیشین دست‌نخورده و "
            "پرسش‌پذیر می‌ماند و هزینهٔ هر به‌روزرسانی لگاریتمی است "
            "نه خطی. هر سطر updates به صورت [نسخهٔ پایه اندیس مقدار] "
            "است و نسخه‌ها درخت می‌سازند نه فقط خط؛ هر سطر queries "
            "[نسخه اندیس] است و info شمار گره‌های رونوشت‌شده را "
            "نشان می‌دهد.\n"
            "مثال: [values, info] = persistentvector([10 20 30 40], "
            "[0 2 99; 0 2 55], [0 2; 1 2; 2 2])",
            (-1, 2), "دادهٔ بزرگ و سامانه"),
    }
