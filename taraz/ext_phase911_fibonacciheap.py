"""Phase 911: Fibonacci heap (fibonacciheap).

Lazy by design: inserts and decrease-key cuts just add trees to
the root list, and all the work is deferred to extract-min, which
consolidates the forest so no two roots share a degree (linking
the larger root under the smaller).  Decrease-key cuts the node
to the root list and cascades through marked ancestors -- a node
that loses a second child is cut too -- which is what keeps
degrees logarithmic.  decreases rows are [id newKey] with ids in
insertion order; info reports root trees, cuts and links.
"""


class _Node:
    __slots__ = ("key", "ident", "children", "parent", "marked",
                 "alive")

    def __init__(self, key, ident):
        self.key = key
        self.ident = ident
        self.children = []
        self.parent = None
        self.marked = False
        self.alive = True

    @property
    def degree(self):
        return len(self.children)


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]
    multi_out = H["multi_out"]
    StructArray = H["StructArray"]

    def num(x):
        return np.array([[float(x)]])

    def fibonacciheap(it, a):
        if len(a) != 3:
            raise EvalError(
                "fibonacciheap سه ورودی می‌خواهد: "
                "[extracted, info] = fibonacciheap(keys, "
                "decreases, extracts)")
        if H["text_of"](a[0]) is not None:
            raise EvalError("fibonacciheap: keys بردار عددی است")
        keys = np.asarray(H["as_array"](a[0]), dtype=float)
        if np.iscomplexobj(keys):
            if np.any(keys.imag != 0):
                raise EvalError("fibonacciheap: keys مختلط نیست")
            keys = keys.real
        if keys.ndim != 2 or min(keys.shape) != 1 \
                or keys.size == 0:
            raise EvalError("fibonacciheap: keys بردار ناتهی است")
        keys = keys.ravel()
        if not np.all(np.isfinite(keys)):
            raise EvalError("fibonacciheap: keys متناهی است")
        if H["text_of"](a[1]) is not None:
            raise EvalError(
                "fibonacciheap: decreases ماتریس [id کلیدتازه] است")
        decreases = np.asarray(H["as_array"](a[1]), dtype=float)
        if decreases.size == 0:
            decreases = np.zeros((0, 2))
        if decreases.ndim != 2 or decreases.shape[1] != 2:
            raise EvalError(
                "fibonacciheap: decreases ماتریس دوستونی "
                "[id کلیدتازه] یا [] است")
        if not np.all(np.isfinite(decreases)):
            raise EvalError("fibonacciheap: decreases متناهی است")
        if H["text_of"](a[2]) is not None:
            raise EvalError("fibonacciheap: extracts اسکالر است")
        raw = np.asarray(H["as_array"](a[2]), dtype=float)
        if raw.size != 1 or raw.ravel()[0] != int(raw.ravel()[0]) \
                or not 0 <= raw.ravel()[0] <= keys.size:
            raise EvalError(
                "fibonacciheap: extracts شمار صحیح میان ۰ تا شمار "
                "کلیدهاست")
        extracts = int(raw.ravel()[0])
        if keys.size > 200000 or decreases.shape[0] > 200000:
            raise EvalError(
                "fibonacciheap: ورودی بیش از اندازه است")

        roots = []
        cuts = 0
        links = 0

        def cut(node):
            nonlocal cuts
            parent = node.parent
            parent.children.remove(node)
            node.parent = None
            node.marked = False
            roots.append(node)
            cuts += 1
            # Cascading cut: a marked parent that loses another
            # child is cut as well.
            while parent.parent is not None:
                grand = parent.parent
                if not parent.marked:
                    parent.marked = True
                    break
                grand.children.remove(parent)
                parent.parent = None
                parent.marked = False
                roots.append(parent)
                cuts += 1
                parent = grand

        nodes = {}
        for ident, key in enumerate(keys, start=1):
            node = _Node(float(key), ident)
            nodes[ident] = node
            roots.append(node)
        for row in decreases:
            ident, new_key = row[0], float(row[1])
            if ident != int(ident) or int(ident) not in nodes:
                raise EvalError(
                    "fibonacciheap: id کاهش کلید میان ۱ تا شمار "
                    "کلیدهاست")
            node = nodes[int(ident)]
            if not node.alive:
                raise EvalError(
                    "fibonacciheap: گرهٔ بیرون‌کشیده‌شده کاهش "
                    "نمی‌یابد")
            if not new_key < node.key:
                raise EvalError(
                    "fibonacciheap: کلید تازه از کلید کنونی "
                    "کوچک‌تر است")
            node.key = new_key
            if node.parent is not None \
                    and new_key < node.parent.key:
                cut(node)

        def extract_min():
            nonlocal links
            best = min(range(len(roots)),
                       key=lambda i: roots[i].key)
            node = roots.pop(best)
            node.alive = False
            for child in node.children:
                child.parent = None
                child.marked = False
                roots.append(child)
            node.children = []
            # Consolidate: link roots of equal degree until all
            # degrees are distinct.
            by_degree = {}
            for tree in roots:
                current = tree
                while current.degree in by_degree:
                    other = by_degree.pop(current.degree)
                    if other.key < current.key:
                        current, other = other, current
                    other.parent = current
                    other.marked = False
                    current.children.append(other)
                    links += 1
                by_degree[current.degree] = current
            roots[:] = list(by_degree.values())
            return node.key

        extracted = [extract_min() for _ in range(extracts)]
        remaining = []
        stack = list(roots)
        while stack:
            node = stack.pop()
            remaining.append(node.key)
            stack.extend(node.children)
        remaining.sort()
        fields = ["remaining", "trees", "cuts", "links", "size"]
        row = {
            "remaining": np.array([remaining], dtype=float)
            if remaining else np.zeros((1, 0)),
            "trees": num(len(roots)),
            "cuts": num(cuts),
            "links": num(links),
            "size": num(len(remaining)),
        }
        info = StructArray(fields, [[row]])
        return multi_out(
            it,
            [np.array([extracted], dtype=float)
             if extracted else np.zeros((1, 0)), info])

    return {
        "fibonacciheap": (
            fibonacciheap,
            "[extracted, info] = fibonacciheap(keys, decreases, "
            "extracts)\n"
            "هرم فیبوناچی تنبل: درج و برش کاهش کلید فقط درختی به "
            "فهرست ریشه‌ها می‌افزایند و همهٔ کار به بیرون‌کشیدن "
            "کمینه وامی‌ماند که جنگل را یکپارچه می‌کند تا هیچ دو "
            "ریشه‌ای درجهٔ یکسان نداشته باشند. کاهش کلید گره را "
            "می‌برد و برش آبشاری از نیاکان نشانه‌دار می‌گذرد. هر "
            "سطر decreases به صورت [id کلیدتازه] است و info درخت‌های "
            "ریشه، برش‌ها و پیوندها را دارد.\n"
            "مثال: [extracted, info] = fibonacciheap([5 3 8 1 9 2], "
            "[5 0], 3)",
            (-1, 2), "دادهٔ بزرگ و سامانه"),
    }
