"""Phase 905: Fenwick tree / binary indexed tree (fenwicktree).

The tree array is built in O(n) by the standard in-place pass
(each cell pushes its sum into the next responsible cell), prefix
sums are answered by walking down lowbit steps, and with a third
input k the smallest index whose prefix sum reaches k is found by
binary lifting on the tree (values must then be nonnegative).
info.tree exposes the internal array so the structure is visible.
"""


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]
    multi_out = H["multi_out"]
    StructArray = H["StructArray"]

    def num(x):
        return np.array([[float(x)]])

    def vector(value, name):
        if H["text_of"](value) is not None:
            raise EvalError(f"fenwicktree: {name} بردار عددی است")
        arr = H["as_array"](value)
        if np.iscomplexobj(arr):
            if np.any(arr.imag != 0):
                raise EvalError(f"fenwicktree: {name} مختلط نیست")
            arr = arr.real
        arr = np.asarray(arr, dtype=float)
        if arr.ndim != 2 or min(arr.shape) != 1 or arr.size == 0:
            raise EvalError(f"fenwicktree: {name} بردار ناتهی است")
        arr = arr.ravel()
        if not np.all(np.isfinite(arr)):
            raise EvalError(f"fenwicktree: {name} متناهی است")
        return arr

    def fenwicktree(it, a):
        if not 2 <= len(a) <= 3:
            raise EvalError(
                "fenwicktree دو یا سه ورودی می‌خواهد: "
                "[prefix, info] = fenwicktree(x, q, k)")
        x = vector(a[0], "x")
        q = vector(a[1], "q")
        if x.size > 1000000 or q.size > 1000000:
            raise EvalError("fenwicktree: ورودی بیش از اندازه است")
        n = x.size
        if np.any(q != np.floor(q)) or np.any(q < 1) \
                or np.any(q > n):
            raise EvalError(
                "fenwicktree: q اندیس‌های صحیح میان ۱ تا طول x است")
        # O(n) build: tree[i] holds the sum of the lowbit(i)
        # values ending at i (1-based internally).
        tree = [0.0] + [float(v) for v in x]
        for i in range(1, n + 1):
            j = i + (i & -i)
            if j <= n:
                tree[j] += tree[i]

        def prefix_sum(idx):
            total = 0.0
            while idx > 0:
                total += tree[idx]
                idx -= idx & -idx
            return total

        prefix = [prefix_sum(int(idx)) for idx in q]
        index_of_k = 0
        if len(a) == 3:
            raw = vector(a[2], "k")
            if raw.size != 1:
                raise EvalError("fenwicktree: k اسکالر است")
            k = float(raw[0])
            if np.any(x < 0):
                raise EvalError(
                    "fenwicktree: برای یافتن اندیس k مقادیر x "
                    "نامنفی‌اند")
            if k > 0 and prefix_sum(n) >= k:
                # Binary lifting: largest idx with prefix < k,
                # answer is idx + 1.
                idx = 0
                step = 1 << (n.bit_length())
                remaining = k
                while step:
                    nxt = idx + step
                    if nxt <= n and tree[nxt] < remaining:
                        remaining -= tree[nxt]
                        idx = nxt
                    step >>= 1
                index_of_k = idx + 1
        fields = ["tree", "total", "indexOfK", "n"]
        row = {
            "tree": np.array([tree[1:]], dtype=float),
            "total": num(prefix_sum(n)),
            "indexOfK": num(index_of_k),
            "n": num(n),
        }
        info = StructArray(fields, [[row]])
        return multi_out(
            it, [np.array([prefix], dtype=float), info])

    return {
        "fenwicktree": (
            fenwicktree,
            "[prefix, info] = fenwicktree(x, q, k)\n"
            "درخت فنویک (درخت شاخص دودویی): آرایهٔ درونی در زمان "
            "خطی ساخته می‌شود و مجموع پیشوندی تا هر اندیس q با گام‌های "
            "lowbit در زمان لگاریتمی پاسخ می‌گیرد. با ورودی سوم k "
            "(و x نامنفی) کوچک‌ترین اندیسی که مجموع پیشوندی‌اش به k "
            "می‌رسد با بالابری دودویی یافته می‌شود و اگر نرسد صفر "
            "است. info آرایهٔ درونی درخت و مجموع کل را دارد.\n"
            "مثال: [prefix, info] = fenwicktree([3 1 4 1 5], "
            "[1 3 5], 8)",
            (-1, 2), "دادهٔ بزرگ و سامانه"),
    }
