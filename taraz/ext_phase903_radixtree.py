"""Phase 903: compressed trie / radix tree (radixtree).

Words are inserted into a Patricia trie: every edge carries a
whole string label, and inserting a word that diverges inside an
edge splits that edge at the longest common prefix, so chains of
single-child nodes never exist.  A prefix query walks down
(possibly stopping in the middle of an edge) and collects the
subtree words in sorted order.
"""


class _Node:
    __slots__ = ("label", "children", "terminal")

    def __init__(self, label):
        self.label = label
        self.children = {}
        self.terminal = False


def _common(a, b):
    n = 0
    limit = min(len(a), len(b))
    while n < limit and a[n] == b[n]:
        n += 1
    return n


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]
    multi_out = H["multi_out"]
    StructArray = H["StructArray"]
    CellArray = H["CellArray"]

    def num(x):
        return np.array([[float(x)]])

    def radixtree(it, a):
        if len(a) != 2:
            raise EvalError(
                "radixtree دو ورودی می‌خواهد: "
                "[matches, info] = radixtree(words, prefix)")
        raw = a[0]
        if isinstance(raw, CellArray):
            items = raw.flat_column_major()
        elif isinstance(raw, H["StringArray"]):
            items = raw.flat_column_major()
        elif H["text_of"](raw) is not None:
            items = [raw]
        else:
            raise EvalError(
                "radixtree: words باید cellstr یا آرایهٔ string "
                "باشد، مانند {'car', 'dog'}")
        if not items:
            raise EvalError("radixtree: فهرست واژه‌ها خالی است")
        if len(items) > 100000:
            raise EvalError("radixtree: واژه‌ها بیش از اندازه‌اند")
        words = []
        for item in items:
            t = H["text_of"](item)
            if t is None:
                raise EvalError(
                    "radixtree: هر واژه باید رشتهٔ متنی باشد")
            if t == "":
                raise EvalError("radixtree: واژهٔ خالی پذیرفته نیست")
            if len(t) > 10000:
                raise EvalError("radixtree: واژه بیش از اندازه بلند است")
            words.append(t)
        prefix = H["text_of"](a[1])
        if prefix is None:
            raise EvalError("radixtree: prefix رشتهٔ متنی است")

        root = _Node("")
        inserted = 0
        for word in words:
            node = root
            rest = word
            while True:
                if rest == "":
                    if not node.terminal:
                        node.terminal = True
                        inserted += 1
                    break
                child = node.children.get(rest[0])
                if child is None:
                    leaf = _Node(rest)
                    leaf.terminal = True
                    node.children[rest[0]] = leaf
                    inserted += 1
                    break
                shared = _common(child.label, rest)
                if shared == len(child.label):
                    node = child
                    rest = rest[shared:]
                    continue
                # Diverge inside the edge: split it at the shared
                # prefix, the old child keeps the remainder.
                middle = _Node(child.label[:shared])
                child.label = child.label[shared:]
                middle.children[child.label[0]] = child
                node.children[rest[0]] = middle
                node = middle
                rest = rest[shared:]
            # loop continues until the word is placed

        # Prefix walk: may end inside an edge label.
        node = root
        rest = prefix
        stem = ""
        found_node = None
        while True:
            if rest == "":
                found_node = node
                break
            child = node.children.get(rest[0])
            if child is None:
                break
            if len(rest) <= len(child.label):
                if child.label.startswith(rest):
                    found_node = child
                    stem += child.label
                break
            if not rest.startswith(child.label):
                break
            stem += child.label
            rest = rest[len(child.label):]
            node = child

        matches = []
        if found_node is not None:
            stack = [(found_node, stem)]
            while stack:
                current, path = stack.pop()
                if current.terminal:
                    matches.append(path)
                for key in sorted(current.children, reverse=True):
                    child = current.children[key]
                    stack.append((child, path + child.label))
            matches.sort()

        nodes = 0
        stack = [root]
        while stack:
            current = stack.pop()
            nodes += 1
            stack.extend(current.children.values())
        fields = ["nWords", "nDuplicates", "nodes", "nMatches",
                  "prefixIsWord"]
        row = {
            "nWords": num(inserted),
            "nDuplicates": num(len(words) - inserted),
            "nodes": num(nodes),
            "nMatches": num(len(matches)),
            "prefixIsWord": num(1.0 if prefix in matches else 0.0),
        }
        info = StructArray(fields, [[row]])
        cell = CellArray([matches]) if matches else CellArray([[]])
        return multi_out(it, [cell, info])

    return {
        "radixtree": (
            radixtree,
            "[matches, info] = radixtree(words, prefix)\n"
            "درخت پیشوندی فشرده (پاتریشیا): هر یال برچسب رشته‌ای "
            "کامل دارد و واژه‌ای که در میانهٔ یال جدا شود آن یال را "
            "در بلندترین پیشوند مشترک می‌شکافد، پس زنجیرهٔ تک‌فرزند "
            "هرگز ساخته نمی‌شود. پرسش پیشوندی تا گره مقصد (حتی در "
            "میانهٔ یال) فرود می‌آید و واژه‌های زیردرخت را مرتب "
            "برمی‌گرداند؛ info شمار واژه‌ها، تکراری‌ها، گره‌ها (با "
            "ریشه) و تطابق‌ها را دارد.\n"
            "مثال: [matches, info] = radixtree("
            "{'car', 'card', 'care', 'dog'}, 'car')",
            (-1, 2), "دادهٔ بزرگ و سامانه"),
    }
