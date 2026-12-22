"""Phase 902: skip list (skiplist).

Keys are inserted into a genuine skip list: each new node draws a
geometric level (p = 1/2) from a seeded generator, so a run is
fully deterministic, and search walks the express lanes down to
the bottom lane, counting key comparisons.  The sorted key list
and the per-key levels in info are read off the bottom lane.
Duplicates are refused.
"""
import random

_MAX_LEVEL = 32


class _Node:
    __slots__ = ("key", "forward")

    def __init__(self, key, level):
        self.key = key
        self.forward = [None] * level


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]
    multi_out = H["multi_out"]
    StructArray = H["StructArray"]

    def num(x):
        return np.array([[float(x)]])

    def vector(value, name):
        if H["text_of"](value) is not None:
            raise EvalError(f"skiplist: {name} بردار عددی است")
        arr = H["as_array"](value)
        if np.iscomplexobj(arr):
            if np.any(arr.imag != 0):
                raise EvalError(f"skiplist: {name} مختلط نیست")
            arr = arr.real
        arr = np.asarray(arr, dtype=float)
        if arr.ndim != 2 or min(arr.shape) != 1 or arr.size == 0:
            raise EvalError(f"skiplist: {name} بردار ناتهی است")
        arr = arr.ravel()
        if not np.all(np.isfinite(arr)):
            raise EvalError(f"skiplist: {name} متناهی است")
        return arr

    def skiplist(it, a):
        if not 2 <= len(a) <= 3:
            raise EvalError(
                "skiplist دو یا سه ورودی می‌خواهد: "
                "[found, info] = skiplist(keys, queries, seed)")
        keys = vector(a[0], "keys")
        queries = vector(a[1], "queries")
        if keys.size > 200000 or queries.size > 200000:
            raise EvalError("skiplist: ورودی بیش از اندازه است")
        seed = 42
        if len(a) == 3:
            raw = vector(a[2], "seed")
            if raw.size != 1 or raw[0] != int(raw[0]):
                raise EvalError("skiplist: seed عدد صحیح است")
            seed = int(raw[0])
        rng = random.Random(seed)
        head = _Node(None, _MAX_LEVEL)
        height = 1
        inserted = 0

        def predecessors(key):
            update = [None] * _MAX_LEVEL
            node = head
            for lvl in range(height - 1, -1, -1):
                nxt = node.forward[lvl]
                while nxt is not None and nxt.key < key:
                    node = nxt
                    nxt = node.forward[lvl]
                update[lvl] = node
            return update

        for raw_key in keys:
            key = float(raw_key)
            update = predecessors(key)
            nxt = update[0].forward[0]
            if nxt is not None and nxt.key == key:
                continue
            level = 1
            while level < _MAX_LEVEL and rng.random() < 0.5:
                level += 1
            if level > height:
                for lvl in range(height, level):
                    update[lvl] = head
                height = level
            node = _Node(key, level)
            for lvl in range(level):
                node.forward[lvl] = update[lvl].forward[lvl]
                update[lvl].forward[lvl] = node
            inserted += 1

        found = []
        comparisons = []
        for raw_q in queries:
            q = float(raw_q)
            node = head
            count = 0
            for lvl in range(height - 1, -1, -1):
                nxt = node.forward[lvl]
                while nxt is not None and nxt.key < q:
                    count += 1
                    node = nxt
                    nxt = node.forward[lvl]
                if nxt is not None:
                    count += 1
            nxt = node.forward[0]
            found.append(1.0 if nxt is not None and nxt.key == q
                         else 0.0)
            comparisons.append(float(count))
        sorted_keys = []
        levels = []
        node = head.forward[0]
        while node is not None:
            sorted_keys.append(node.key)
            levels.append(float(len(node.forward)))
            node = node.forward[0]
        fields = ["sorted", "levels", "height", "comparisons",
                  "nKeys", "nDuplicates", "seed"]
        row = {
            "sorted": np.array([sorted_keys], dtype=float),
            "levels": np.array([levels], dtype=float),
            "height": num(height),
            "comparisons": np.array([comparisons], dtype=float),
            "nKeys": num(inserted),
            "nDuplicates": num(keys.size - inserted),
            "seed": num(seed),
        }
        info = StructArray(fields, [[row]])
        return multi_out(
            it, [np.array([found], dtype=float), info])

    return {
        "skiplist": (
            skiplist,
            "[found, info] = skiplist(keys, queries, seed)\n"
            "فهرست پرشی راستین: هر کلید تازه سطحی هندسی با احتمال "
            "نیم می‌گیرد و جست‌وجو از خطوط سریع بالا به خط زیرین "
            "فرود می‌آید. seed (پیش‌فرض ۴۲) ساخت را کاملاً قطعی "
            "می‌کند و کلید تکراری درج نمی‌شود. found پاسخ هر پرسش "
            "است و info کلیدهای مرتب خط زیرین، سطح هر کلید، ارتفاع "
            "فهرست و شمار مقایسه‌های هر جست‌وجو را دارد.\n"
            "مثال: [found, info] = skiplist([30 10 50 20 40], "
            "[20 25 50], 7)",
            (-1, 2), "دادهٔ بزرگ و سامانه"),
    }
