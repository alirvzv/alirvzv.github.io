"""Phase 758: B-tree with insert, delete and search (btree).

CLRS B-tree of minimum degree t: every non-root node holds
t-1..2t-1 keys, all leaves sit at one depth.  Insertion splits
full nodes on the way down; deletion borrows from siblings or
merges, shrinking the root when it empties.  The result reports
the inorder sequence, height, node count, a level-by-level
rendering, search outcomes for query keys, and an invariant
check (occupancy, ordering, uniform leaf depth) run over the
final tree.
"""
import bisect


class _Node:
    __slots__ = ("keys", "children", "leaf")

    def __init__(self, leaf):
        self.keys = []
        self.children = []
        self.leaf = leaf


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]
    StructArray = H["StructArray"]
    CellArray = H["CellArray"]

    def num(x):
        return np.array([[float(x)]])

    def rowvec(xs):
        return np.array([list(xs)], dtype=float) if xs else \
            np.empty((1, 0))

    def vec(v, what):
        try:
            arr = np.asarray(H["as_array"](v), dtype=float)
        except Exception:
            raise EvalError(f"btree: {what} بردار عددی است") \
                from None
        out = [float(x) for x in arr.ravel(order="F")]
        if not all(np.isfinite(out)):
            raise EvalError(f"btree: {what} باید متناهی باشد")
        return out

    def btree(it, a):
        if len(a) not in (2, 3, 4):
            raise EvalError("btree کلیدها، درجهٔ کمینه t، پرسش‌ها و "
                            "حذف‌ها می‌خواهد: out = btree([10 20 5 "
                            "6 12], 2, [6 99])")
        keys = vec(a[0], "کلیدها")
        if not keys:
            raise EvalError("btree: دست‌کم یک کلید لازم است")
        if len(keys) > 100000:
            raise EvalError("btree: بیش از 100000 کلید پذیرفته "
                            "نمی‌شود")
        try:
            tv = float(H["scalar"](a[1]))
        except EvalError:
            raise EvalError("btree: درجهٔ کمینه t عدد صحیح است") \
                from None
        if tv != int(tv) or not 2 <= tv <= 1000:
            raise EvalError("btree: درجهٔ کمینه t میان 2 و 1000 "
                            "است")
        t = int(tv)
        queries = vec(a[2], "پرسش‌ها") if len(a) >= 3 else []
        deletions = vec(a[3], "حذف‌ها") if len(a) == 4 else []

        root = _Node(True)

        def split_child(parent, i):
            full = parent.children[i]
            new = _Node(full.leaf)
            median = full.keys[t - 1]
            new.keys = full.keys[t:]
            full.keys = full.keys[:t - 1]
            if not full.leaf:
                new.children = full.children[t:]
                full.children = full.children[:t]
            parent.keys.insert(i, median)
            parent.children.insert(i + 1, new)

        def insert_nonfull(node, key):
            i = bisect.bisect_left(node.keys, key)
            if node.leaf:
                if i < len(node.keys) and node.keys[i] == key:
                    return False
                node.keys.insert(i, key)
                return True
            if i < len(node.keys) and node.keys[i] == key:
                return False
            if len(node.children[i].keys) == 2 * t - 1:
                split_child(node, i)
                if key == node.keys[i]:
                    return False
                if key > node.keys[i]:
                    i += 1
            return insert_nonfull(node.children[i], key)

        inserted = 0
        for key in keys:
            if len(root.keys) == 2 * t - 1:
                new_root = _Node(False)
                new_root.children = [root]
                root = new_root
                split_child(root, 0)
            if insert_nonfull(root, key):
                inserted += 1

        def merge_children(node, i):
            left, right = node.children[i], node.children[i + 1]
            left.keys = left.keys + [node.keys[i]] + right.keys
            if not left.leaf:
                left.children = left.children + right.children
            node.keys.pop(i)
            node.children.pop(i + 1)
            return left

        def delete(node, key):
            i = bisect.bisect_left(node.keys, key)
            if i < len(node.keys) and node.keys[i] == key:
                if node.leaf:
                    node.keys.pop(i)
                    return True
                left, right = node.children[i], node.children[i + 1]
                if len(left.keys) >= t:
                    pred = left
                    while not pred.leaf:
                        pred = pred.children[-1]
                    node.keys[i] = pred.keys[-1]
                    return delete(left, pred.keys[-1])
                if len(right.keys) >= t:
                    succ = right
                    while not succ.leaf:
                        succ = succ.children[0]
                    node.keys[i] = succ.keys[0]
                    return delete(right, succ.keys[0])
                merged = merge_children(node, i)
                return delete(merged, key)
            if node.leaf:
                return False
            child = node.children[i]
            if len(child.keys) == t - 1:
                left = node.children[i - 1] if i > 0 else None
                right = node.children[i + 1] \
                    if i + 1 < len(node.children) else None
                if left is not None and len(left.keys) >= t:
                    child.keys.insert(0, node.keys[i - 1])
                    node.keys[i - 1] = left.keys.pop()
                    if not child.leaf:
                        child.children.insert(
                            0, left.children.pop())
                elif right is not None and len(right.keys) >= t:
                    child.keys.append(node.keys[i])
                    node.keys[i] = right.keys.pop(0)
                    if not child.leaf:
                        child.children.append(right.children.pop(0))
                elif left is not None:
                    child = merge_children(node, i - 1)
                else:
                    child = merge_children(node, i)
            return delete(child, key)

        deleted = 0
        for key in deletions:
            if delete(root, key):
                deleted += 1
            if not root.keys and not root.leaf:
                root = root.children[0]

        def search(key):
            node, depth = root, 1
            while True:
                i = bisect.bisect_left(node.keys, key)
                if i < len(node.keys) and node.keys[i] == key:
                    return True, depth
                if node.leaf:
                    return False, depth
                node = node.children[i]
                depth += 1

        found, depths = [], []
        for q in queries:
            f, d = search(q)
            found.append(f)
            depths.append(d)

        inorder = []
        levels = []
        node_count = 0
        leaf_depths = set()
        invariants_ok = True

        def walk(node, depth, lo, hi, is_root):
            nonlocal node_count, invariants_ok
            node_count += 1
            while len(levels) <= depth:
                levels.append([])
            levels[depth].append(
                "[" + " ".join(_fmt(k) for k in node.keys) + "]")
            if node.keys != sorted(node.keys) \
                    or len(set(node.keys)) != len(node.keys):
                invariants_ok = False
            if not is_root and not (t - 1 <= len(node.keys)
                                    <= 2 * t - 1):
                invariants_ok = False
            if is_root and len(node.keys) > 2 * t - 1:
                invariants_ok = False
            if any(not (lo < k < hi) for k in node.keys):
                invariants_ok = False
            if node.leaf:
                leaf_depths.add(depth)
                inorder.extend(node.keys)
                return
            if len(node.children) != len(node.keys) + 1:
                invariants_ok = False
            bounds = [lo] + node.keys + [hi]
            for i, child in enumerate(node.children):
                walk(child, depth + 1, bounds[i], bounds[i + 1],
                     False)
                if i < len(node.keys):
                    inorder.append(node.keys[i])

        def _fmt(k):
            return str(int(k)) if float(k).is_integer() else repr(k)

        walk(root, 0, -np.inf, np.inf, True)
        if len(leaf_depths) > 1 or inorder != sorted(inorder):
            invariants_ok = False
        height = len(levels)
        fields = ["inorder", "height", "nodeCount", "keyCount",
                  "minDegree", "levels", "found", "searchDepths",
                  "inserted", "deleted", "invariantsOk", "rootKeys"]
        row = {
            "inorder": rowvec(inorder),
            "height": num(height),
            "nodeCount": num(node_count),
            "keyCount": num(len(inorder)),
            "minDegree": num(t),
            "levels": CellArray(
                [[" ".join(level) for level in levels]]),
            "found": np.array([found], dtype=bool) if found
            else np.empty((1, 0), dtype=bool),
            "searchDepths": rowvec(depths),
            "inserted": num(inserted),
            "deleted": num(deleted),
            "invariantsOk": H["logical_scalar"](invariants_ok),
            "rootKeys": rowvec(root.keys),
        }
        return StructArray(fields, [[row]])

    return {"btree": (
        btree,
        "out = btree(keys, t, queries, deletions)\n"
        "درخت B با درجهٔ کمینهٔ t به روش CLRS: هر گرهٔ ناریشه "
        "t-1 تا 2t-1 کلید دارد و همهٔ برگ‌ها در یک ژرفا هستند؛ "
        "درج گره‌های پر را در راه پایین شکاف می‌دهد و حذف از خواهر "
        "وام می‌گیرد یا ادغام می‌کند و ریشهٔ تهی‌شده را کوتاه "
        "می‌کند. خروجی پیمایش میان‌ترتیب، ارتفاع، شمار گره و کلید، "
        "نمایش سطح‌به‌سطح، نتیجه و ژرفای جست‌وجوی پرسش‌ها و وارسی "
        "ناورداهای درخت (گنجایش، ترتیب، هم‌ژرفایی برگ‌ها) را دارد.\n"
        "مثال: out = btree([10 20 5 6 12 30 7 17], 2, [6 99], "
        "[10]);",
        (-1, 1), "دادهٔ بزرگ و سامانه")}
