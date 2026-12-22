"""Phase 909: rope string (ropestring).

Text pieces become leaves of a balanced binary tree whose internal
nodes store the weight (character count) of their left subtree,
so indexing, substring and split descend by weight in O(log n +
output) instead of copying the whole string.  The substring is
collected by traversing only the overlapping leaves; split cuts
the rope at a position and info.left / info.right are the two
halves.  Indices are 1-based and inclusive.
"""


class _Node:
    __slots__ = ("text", "left", "right", "weight", "length")

    def __init__(self, text=None, left=None, right=None):
        self.text = text
        self.left = left
        self.right = right
        if text is not None:
            self.weight = len(text)
            self.length = len(text)
        else:
            self.weight = left.length
            self.length = left.length + right.length


def _build(leaves, lo, hi):
    if hi - lo == 1:
        return leaves[lo]
    mid = (lo + hi) // 2
    return _Node(left=_build(leaves, lo, mid),
                 right=_build(leaves, mid, hi))


def _flatten(node, out):
    if node.text is not None:
        out.append(node.text)
        return
    _flatten(node.left, out)
    _flatten(node.right, out)


def _substring(node, start, count, out):
    # start/count are 0-based within this subtree.
    if count <= 0:
        return
    if node.text is not None:
        out.append(node.text[start:start + count])
        return
    if start < node.weight:
        _substring(node.left, start,
                   min(count, node.weight - start), out)
    if start + count > node.weight:
        _substring(node.right, max(0, start - node.weight),
                   start + count - node.weight
                   - max(0, start - node.weight), out)


def _split(node, k):
    # Split after k characters (0 <= k <= length); either side
    # may come back None for an empty half.
    if k == 0:
        return None, node
    if k == node.length:
        return node, None
    if node.text is not None:
        return _Node(node.text[:k]), _Node(node.text[k:])
    if k < node.weight:
        left, right = _split(node.left, k)
        return left, _Node(left=right, right=node.right)
    if k > node.weight:
        left, right = _split(node.right, k - node.weight)
        return _Node(left=node.left, right=left), right
    return node.left, node.right


def _height(node):
    if node.text is not None:
        return 0
    return 1 + max(_height(node.left), _height(node.right))


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]
    multi_out = H["multi_out"]
    StructArray = H["StructArray"]

    def num(x):
        return np.array([[float(x)]])

    def ropestring(it, a):
        if len(a) != 3:
            raise EvalError(
                "ropestring سه ورودی می‌خواهد: "
                "[sub, info] = ropestring(parts, l, r)")
        raw = a[0]
        if isinstance(raw, H["CellArray"]):
            items = raw.flat_column_major()
        elif isinstance(raw, H["StringArray"]):
            items = raw.flat_column_major()
        elif H["text_of"](raw) is not None:
            items = [raw]
        else:
            raise EvalError(
                "ropestring: parts باید cellstr یا آرایهٔ string "
                "باشد، مانند {'hello ', 'world'}")
        if not items:
            raise EvalError("ropestring: قطعه‌ها خالی‌اند")
        if len(items) > 100000:
            raise EvalError("ropestring: قطعه‌ها بیش از اندازه‌اند")
        parts = []
        for item in items:
            t = H["text_of"](item)
            if t is None:
                raise EvalError(
                    "ropestring: هر قطعه رشتهٔ متنی است")
            parts.append(t)
        total = sum(len(p) for p in parts)
        if total == 0:
            raise EvalError("ropestring: متن کلی خالی است")
        if total > 1000000:
            raise EvalError("ropestring: متن بیش از اندازه بلند است")
        bounds = []
        for value, name in ((a[1], "l"), (a[2], "r")):
            if H["text_of"](value) is not None:
                raise EvalError(f"ropestring: {name} اسکالر است")
            arr = np.asarray(H["as_array"](value), dtype=float)
            if arr.size != 1 or arr.ravel()[0] != int(arr.ravel()[0]):
                raise EvalError(f"ropestring: {name} عدد صحیح است")
            bounds.append(int(arr.ravel()[0]))
        lo, hi = bounds
        if not 1 <= lo <= hi <= total:
            raise EvalError(
                "ropestring: بازهٔ [l r] درون ۱ تا طول متن است")
        leaves = [_Node(p) for p in parts if p != ""]
        rope = _build(leaves, 0, len(leaves))
        out = []
        _substring(rope, lo - 1, hi - lo + 1, out)
        sub = "".join(out)
        left_rope, right_rope = _split(rope, hi)
        left_parts, right_parts, full_parts = [], [], []
        if left_rope is not None:
            _flatten(left_rope, left_parts)
        if right_rope is not None:
            _flatten(right_rope, right_parts)
        _flatten(rope, full_parts)
        fields = ["full", "left", "right", "length", "height",
                  "leaves"]
        row = {
            "full": "".join(full_parts),
            "left": "".join(left_parts),
            "right": "".join(right_parts),
            "length": num(total),
            "height": num(_height(rope)),
            "leaves": num(len(leaves)),
        }
        info = StructArray(fields, [[row]])
        return multi_out(it, [sub, info])

    return {
        "ropestring": (
            ropestring,
            "[sub, info] = ropestring(parts, l, r)\n"
            "طناب متنی: قطعه‌ها برگ‌های درخت دودویی متوازنی‌اند که "
            "هر گره درونی وزن (شمار نویسه‌های زیردرخت چپ) دارد، پس "
            "زیررشته و برش با فرود بر پایهٔ وزن و بدون رونوشت کل متن "
            "انجام می‌شود. sub زیررشتهٔ [l r] یک‌مبنا و شامل دو سر "
            "است و info متن کامل، دو نیمهٔ برش در r، طول، ارتفاع "
            "(یال) و شمار برگ‌ها را دارد.\n"
            "مثال: [sub, info] = ropestring("
            "{'hello ', 'brave ', 'new ', 'world'}, 7, 11)",
            (-1, 2), "دادهٔ بزرگ و سامانه"),
    }
