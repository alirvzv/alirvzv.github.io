"""Phase 262: edit distance (levenshtein, neareststr).

Classic Levenshtein distance (insert/delete/substitute, unit cost)
computed with the two-row dynamic program, O(len(a)*len(b)) time and
O(len(b)) memory.  neareststr picks the candidate with the smallest
distance (first one wins ties) -- the usual spell-suggestion helper.
"""


def _distance(a, b):
    if a == b:
        return 0
    if len(a) < len(b):
        a, b = b, a
    if not b:
        return len(a)
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1,          # delete
                           cur[j - 1] + 1,       # insert
                           prev[j - 1] + (ca != cb)))  # substitute
        prev = cur
    return prev[-1]


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]
    multi_out = H["multi_out"]

    def text(name, v):
        t = H["text_of"](v)
        if t is None:
            raise EvalError(f"{name}: ورودی باید رشتهٔ متنی باشد")
        return t

    def ignore_case(name, a, idx):
        if len(a) == idx:
            return False
        if len(a) != idx + 1:
            raise EvalError(f"{name}: ورودی اضافی نامعتبر است")
        v = a[idx]
        t = H["text_of"](v)
        if t is not None:
            if t.strip().lower() in ("ignorecase", "i"):
                return True
            raise EvalError(f"{name}: گزینهٔ متنی فقط 'ignorecase' است")
        try:
            return bool(H["scalar"](v))
        except EvalError:
            raise EvalError(f"{name}: گزینهٔ سوم باید منطقی یا "
                            "'ignorecase' باشد") from None

    def levenshtein(it, a):
        if len(a) not in (2, 3):
            raise EvalError("levenshtein دو ورودی می‌خواهد: "
                            "[d, sim] = levenshtein(a, b)")
        x = text("levenshtein", a[0])
        y = text("levenshtein", a[1])
        if ignore_case("levenshtein", a, 2):
            x, y = x.lower(), y.lower()
        d = _distance(x, y)
        longest = max(len(x), len(y))
        sim = 1.0 if longest == 0 else 1.0 - d / longest
        return multi_out(it, [np.array([[float(d)]]),
                              np.array([[sim]])])

    def neareststr(it, a):
        if len(a) not in (2, 3):
            raise EvalError("neareststr دو ورودی می‌خواهد: "
                            "[best, d, idx] = neareststr(word, candidates)")
        word = text("neareststr", a[0])
        cand = a[1]
        if isinstance(cand, H["CellArray"]):
            items = cand.flat_column_major()
        elif isinstance(cand, H["StringArray"]):
            items = cand.flat_column_major()
        else:
            raise EvalError("neareststr: نامزدها باید cellstr یا آرایهٔ "
                            "string باشند، مانند {'cat', 'dog'}")
        if not items:
            raise EvalError("neareststr: فهرست نامزدها خالی است")
        texts = []
        for item in items:
            t = H["text_of"](item)
            if t is None:
                raise EvalError("neareststr: هر نامزد باید رشتهٔ متنی باشد")
            texts.append(t)
        ic = ignore_case("neareststr", a, 2)
        probe = word.lower() if ic else word
        best_i, best_d = 0, None
        for i, t in enumerate(texts):
            d = _distance(probe, t.lower() if ic else t)
            if best_d is None or d < best_d:
                best_i, best_d = i, d
        return multi_out(it, [texts[best_i],
                              np.array([[float(best_d)]]),
                              np.array([[float(best_i + 1)]])])

    return {
        "levenshtein": (
            levenshtein,
            "[d, sim] = levenshtein(a, b)  یا  levenshtein(a, b, 'ignorecase')\n"
            "فاصلهٔ ویرایش لونشتاین میان دو رشته (درج، حذف و جایگزینی با "
            "هزینهٔ یک) و شباهت نرمال‌شدهٔ sim = 1 - d/max(len) میان صفر و یک.\n"
            "مثال: [d, sim] = levenshtein('kitten', 'sitting')",
            (-1, 2), "متن و رشته"),
        "neareststr": (
            neareststr,
            "[best, d, idx] = neareststr(word, candidates)\n"
            "نزدیک‌ترین رشته از فهرست نامزدها (cellstr یا string) بر پایهٔ "
            "فاصلهٔ ویرایش؛ در تساوی نخستین نامزد برنده است. خروجی‌ها: خود "
            "رشته، فاصله و اندیس یک‌مبنای آن.\n"
            "مثال: [best, d] = neareststr('aple', {'apple', 'banana', 'grape'})",
            (-1, 3), "متن و رشته"),
    }
