"""Phase 967: API stability check (apistability).

Diffs two public name lists: removed names are breaking, added
names are a feature, neither is a patch.  Returns the recommended
semantic-version bump plus the exact removed / added / kept sets
and a stability score (kept share of the old surface).
"""


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]
    multi_out = H["multi_out"]
    StructArray = H["StructArray"]
    CellArray = H["CellArray"]
    StringArray = H["StringArray"]

    def num(x):
        return np.array([[float(x)]])

    def names(value, label):
        text = H["text_of"](value)
        if text is not None:
            return [text]
        if isinstance(value, CellArray):
            out = []
            for item in value.flat_column_major():
                item_text = H["text_of"](item)
                if item_text is None:
                    raise EvalError(
                        f"apistability: {label} فهرست نام‌های متنی است")
                out.append(item_text)
            return out
        if isinstance(value, StringArray):
            return list(value.flat_column_major())
        raise EvalError(
            f"apistability: {label} فهرست نام‌های متنی است")

    def apistability(it, a):
        if len(a) != 2:
            raise EvalError(
                "apistability دو ورودی می‌خواهد: "
                "[bump, info] = apistability(oldNames, newNames)")
        old = names(a[0], "oldNames")
        new = names(a[1], "newNames")
        for label, lst in (("oldNames", old), ("newNames", new)):
            if len(lst) != len(set(lst)):
                raise EvalError(
                    f"apistability: در {label} نام تکراری است")
            if any(not n.strip() for n in lst):
                raise EvalError(
                    f"apistability: در {label} نام تهی است")
        old_set, new_set = set(old), set(new)
        removed = sorted(old_set - new_set)
        added = sorted(new_set - old_set)
        kept = sorted(old_set & new_set)
        breaking = bool(removed)
        bump = "major" if breaking else (
            "minor" if added else "patch")
        score = (100.0 * len(kept) / len(old_set)
                 if old_set else 100.0)
        fields = ["removed", "added", "kept", "nRemoved", "nAdded",
                  "nKept", "breaking", "score"]
        row = {
            "removed": CellArray([[n] for n in removed]),
            "added": CellArray([[n] for n in added]),
            "kept": CellArray([[n] for n in kept]),
            "nRemoved": num(len(removed)),
            "nAdded": num(len(added)),
            "nKept": num(len(kept)),
            "breaking": num(1 if breaking else 0),
            "score": num(score),
        }
        info = StructArray(fields, [[row]])
        return multi_out(it, [bump, info])

    return {
        "apistability": (
            apistability,
            "[bump, info] = apistability(oldNames, newNames)\n"
            "پایداری API را با سنجش دو فهرست نام عمومی وارسی "
            "می‌کند: نام حذف‌شده تغییر شکننده و افزایش major، نام "
            "افزوده‌شده ویژگی تازه و افزایش minor و هیچ‌کدام "
            "patch است. مجموعه‌های دقیق حذف‌شده و افزوده‌شده و "
            "مانده و امتیاز پایداری، سهم مانده از سطح قدیمی، "
            "گزارش می‌شوند.\n"
            "مثال: [bump, info] = apistability({'a', 'b', 'c'}, {'a', 'b', 'd'})",
            (-1, 2), "ابزار توسعه"),
    }
