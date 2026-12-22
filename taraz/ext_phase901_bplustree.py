"""Phase 901: B+ tree (bplustree).

Keys are inserted one by one into a genuine B+ tree of the given
order (maximum keys per node, default 4): leaves hold every key and
are chained left to right, internal nodes hold separator keys only,
and a node that overflows splits, promoting a separator to its
parent (a new root when the old root splits).  Queries are answered
by descending the tree; the sorted key list in info comes from
walking the leaf chain, never from sorting the input.
"""


class _Node:
    __slots__ = ("keys", "children", "leaf", "next")

    def __init__(self, leaf):
        self.keys = []
        self.children = []
        self.leaf = leaf
        self.next = None


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]
    multi_out = H["multi_out"]
    StructArray = H["StructArray"]

    def num(x):
        return np.array([[float(x)]])

    def vector(value, name):
        if H["text_of"](value) is not None:
            raise EvalError(f"bplustree: {name} بردار عددی است")
        arr = H["as_array"](value)
        if np.iscomplexobj(arr):
            if np.any(arr.imag != 0):
                raise EvalError(f"bplustree: {name} مختلط نیست")
            arr = arr.real
        arr = np.asarray(arr, dtype=float)
        if arr.ndim != 2 or min(arr.shape) != 1 or arr.size == 0:
            raise EvalError(f"bplustree: {name} بردار ناتهی است")
        arr = arr.ravel()
        if not np.all(np.isfinite(arr)):
            raise EvalError(f"bplustree: {name} متناهی است")
        return arr

    def insert(root, key, order):
        # Descend to the leaf, remembering the path for splits.
        path = []
        node = root
        while not node.leaf:
            idx = 0
            while idx < len(node.keys) and key >= node.keys[idx]:
                idx += 1
            path.append((node, idx))
            node = node.children[idx]
        if key in node.keys:
            return root, False
        pos = 0
        while pos < len(node.keys) and node.keys[pos] < key:
            pos += 1
        node.keys.insert(pos, key)
        if len(node.keys) <= order:
            return root, True
        # Split the leaf: left keeps ceil((order+1)/2) keys, the
        # first key of the right leaf is the separator (copied up).
        split_at = (len(node.keys) + 1) // 2
        right = _Node(True)
        right.keys = node.keys[split_at:]
        node.keys = node.keys[:split_at]
        right.next = node.next
        node.next = right
        sep = right.keys[0]
        child = right
        while True:
            if not path:
                new_root = _Node(False)
                new_root.keys = [sep]
                new_root.children = [node, child]
                return new_root, True
            parent, idx = path.pop()
            parent.keys.insert(idx, sep)
            parent.children.insert(idx + 1, child)
            if len(parent.keys) <= order:
                return root, True
            # Split the internal node: the middle key moves up and
            # leaves this level (separators are not stored below).
            mid = len(parent.keys) // 2
            sep = parent.keys[mid]
            right = _Node(False)
            right.keys = parent.keys[mid + 1:]
            right.children = parent.children[mid + 1:]
            parent.keys = parent.keys[:mid]
            parent.children = parent.children[:mid + 1]
            node, child = parent, right

    def contains(root, key):
        node = root
        while not node.leaf:
            idx = 0
            while idx < len(node.keys) and key >= node.keys[idx]:
                idx += 1
            node = node.children[idx]
        return key in node.keys

    def bplustree(it, a):
        if not 2 <= len(a) <= 3:
            raise EvalError(
                "bplustree دو یا سه ورودی می‌خواهد: "
                "[found, info] = bplustree(keys, queries, order)")
        keys = vector(a[0], "keys")
        queries = vector(a[1], "queries")
        if keys.size > 200000 or queries.size > 200000:
            raise EvalError("bplustree: ورودی بیش از اندازه است")
        order = 4
        if len(a) == 3:
            raw = vector(a[2], "order")
            if raw.size != 1 or raw[0] != int(raw[0]) \
                    or not 2 <= raw[0] <= 64:
                raise EvalError(
                    "bplustree: order عدد صحیح میان ۲ تا ۶۴ است "
                    "(بیشینهٔ کلید هر گره)")
            order = int(raw[0])
        root = _Node(True)
        inserted = 0
        for key in keys:
            root, fresh = insert(root, float(key), order)
            inserted += fresh
        found = np.array([[1.0 if contains(root, float(q)) else 0.0
                           for q in queries]])
        # Height, node and leaf counts by one bounded walk; the
        # sorted keys come from the leaf chain.
        height = 1
        node = root
        while not node.leaf:
            height += 1
            node = node.children[0]
        sorted_keys = []
        leaves = 0
        leaf = node
        while leaf is not None:
            leaves += 1
            sorted_keys.extend(leaf.keys)
            leaf = leaf.next
        nodes = 0
        stack = [root]
        while stack:
            current = stack.pop()
            nodes += 1
            stack.extend(current.children)
        fields = ["sorted", "height", "leaves", "nodes", "order",
                  "nKeys", "nDuplicates", "minKey", "maxKey"]
        row = {
            "sorted": np.array([sorted_keys], dtype=float),
            "height": num(height),
            "leaves": num(leaves),
            "nodes": num(nodes),
            "order": num(order),
            "nKeys": num(inserted),
            "nDuplicates": num(keys.size - inserted),
            "minKey": num(sorted_keys[0]),
            "maxKey": num(sorted_keys[-1]),
        }
        info = StructArray(fields, [[row]])
        return multi_out(it, [found, info])

    return {
        "bplustree": (
            bplustree,
            "[found, info] = bplustree(keys, queries, order)\n"
            "درخت B+ راستین: کلیدها یک‌به‌یک درج می‌شوند، برگ‌ها همهٔ "
            "کلیدها را نگه می‌دارند و زنجیره‌وار به هم پیوسته‌اند و "
            "گره‌های درونی فقط کلید جداساز دارند؛ گره سرریز شکافته "
            "می‌شود و جداساز به والد برمی‌خیزد. order بیشینهٔ کلید هر "
            "گره است (پیش‌فرض ۴) و کلید تکراری درج نمی‌شود. found "
            "پاسخ جست‌وجوی هر پرسش است و info فهرست مرتب کلیدها از "
            "زنجیرهٔ برگ‌ها، ارتفاع، شمار برگ و گره و شمار تکراری‌ها "
            "را دارد.\n"
            "مثال: [found, info] = bplustree([30 10 50 20 40], "
            "[20 25 50], 3)",
            (-1, 2), "دادهٔ بزرگ و سامانه"),
    }
