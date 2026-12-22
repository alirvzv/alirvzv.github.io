"""Phase 910: pairing heap (pairingheap).

Insert and decrease-key are a single meld (the smaller root wins,
the loser becomes its leftmost child); extract-min removes the
root and re-pairs its children in the classic two passes --
pair neighbours left to right, then fold the results right to
left.  Nodes carry insertion ids so decrease-key can name its
target: decreases rows are [id newKey].  info counts melds and
cuts so the lazy structure is visible.
"""


class _Node:
    __slots__ = ("key", "ident", "children", "parent", "alive")

    def __init__(self, key, ident):
        self.key = key
        self.ident = ident
        self.children = []
        self.parent = None
        self.alive = True


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]
    multi_out = H["multi_out"]
    StructArray = H["StructArray"]

    def num(x):
        return np.array([[float(x)]])

    def pairingheap(it, a):
        if len(a) != 3:
            raise EvalError(
                "pairingheap سه ورودی می‌خواهد: "
                "[extracted, info] = pairingheap(keys, decreases, "
                "extracts)")
        if H["text_of"](a[0]) is not None:
            raise EvalError("pairingheap: keys بردار عددی است")
        keys = np.asarray(H["as_array"](a[0]), dtype=float)
        if np.iscomplexobj(keys):
            if np.any(keys.imag != 0):
                raise EvalError("pairingheap: keys مختلط نیست")
            keys = keys.real
        if keys.ndim != 2 or min(keys.shape) != 1 \
                or keys.size == 0:
            raise EvalError("pairingheap: keys بردار ناتهی است")
        keys = keys.ravel()
        if not np.all(np.isfinite(keys)):
            raise EvalError("pairingheap: keys متناهی است")
        if H["text_of"](a[1]) is not None:
            raise EvalError(
                "pairingheap: decreases ماتریس [id کلیدتازه] است")
        decreases = np.asarray(H["as_array"](a[1]), dtype=float)
        if decreases.size == 0:
            decreases = np.zeros((0, 2))
        if decreases.ndim != 2 or decreases.shape[1] != 2:
            raise EvalError(
                "pairingheap: decreases ماتریس دوستونی "
                "[id کلیدتازه] یا [] است")
        if not np.all(np.isfinite(decreases)):
            raise EvalError("pairingheap: decreases متناهی است")
        if H["text_of"](a[2]) is not None:
            raise EvalError("pairingheap: extracts اسکالر است")
        raw = np.asarray(H["as_array"](a[2]), dtype=float)
        if raw.size != 1 or raw.ravel()[0] != int(raw.ravel()[0]) \
                or not 0 <= raw.ravel()[0] <= keys.size:
            raise EvalError(
                "pairingheap: extracts شمار صحیح میان ۰ تا شمار "
                "کلیدهاست")
        extracts = int(raw.ravel()[0])
        if keys.size > 200000 or decreases.shape[0] > 200000:
            raise EvalError("pairingheap: ورودی بیش از اندازه است")

        melds = 0
        cuts = 0

        def meld(x, y):
            nonlocal melds
            if x is None:
                return y
            if y is None:
                return x
            melds += 1
            if y.key < x.key:
                x, y = y, x
            y.parent = x
            x.children.insert(0, y)
            x.parent = None
            return x

        nodes = {}
        root = None
        for ident, key in enumerate(keys, start=1):
            node = _Node(float(key), ident)
            nodes[ident] = node
            root = meld(root, node)
        for row in decreases:
            ident, new_key = row[0], float(row[1])
            if ident != int(ident) or int(ident) not in nodes:
                raise EvalError(
                    "pairingheap: id کاهش کلید میان ۱ تا شمار "
                    "کلیدهاست")
            node = nodes[int(ident)]
            if not node.alive:
                raise EvalError(
                    "pairingheap: گرهٔ بیرون‌کشیده‌شده کاهش نمی‌یابد")
            if not new_key < node.key:
                raise EvalError(
                    "pairingheap: کلید تازه از کلید کنونی کوچک‌تر "
                    "است")
            node.key = new_key
            if node is not root:
                node.parent.children.remove(node)
                node.parent = None
                cuts += 1
                root = meld(root, node)
        extracted = []
        for _ in range(extracts):
            extracted.append(root.key)
            root.alive = False
            children = root.children
            for child in children:
                child.parent = None
            # Two-pass pairing of the orphaned children.
            paired = []
            i = 0
            while i + 1 < len(children):
                paired.append(meld(children[i], children[i + 1]))
                i += 2
            if i < len(children):
                paired.append(children[i])
            root = None
            for tree in reversed(paired):
                root = meld(root, tree)
        remaining = []
        stack = [root] if root is not None else []
        while stack:
            node = stack.pop()
            remaining.append(node.key)
            stack.extend(node.children)
        remaining.sort()
        fields = ["remaining", "melds", "cuts", "size"]
        row = {
            "remaining": np.array([remaining], dtype=float)
            if remaining else np.zeros((1, 0)),
            "melds": num(melds),
            "cuts": num(cuts),
            "size": num(len(remaining)),
        }
        info = StructArray(fields, [[row]])
        return multi_out(
            it,
            [np.array([extracted], dtype=float)
             if extracted else np.zeros((1, 0)), info])

    return {
        "pairingheap": (
            pairingheap,
            "[extracted, info] = pairingheap(keys, decreases, "
            "extracts)\n"
            "هرم جفت‌سازی: درج و کاهش کلید هر دو یک ادغام‌اند (ریشهٔ "
            "کوچک‌تر می‌برد و بازنده فرزند چپ‌ترینش می‌شود) و "
            "بیرون‌کشیدن کمینه فرزندان ریشه را در دو گذر کلاسیک "
            "دوباره جفت می‌کند. هر سطر decreases به صورت [id "
            "کلیدتازه] با id ترتیب درج است و extracts شمار "
            "بیرون‌کشیدن‌هاست؛ info کلیدهای ماندهٔ مرتب و شمار "
            "ادغام‌ها و برش‌ها را دارد.\n"
            "مثال: [extracted, info] = pairingheap([5 3 8 1 9 2], "
            "[5 0], 3)",
            (-1, 2), "دادهٔ بزرگ و سامانه"),
    }
