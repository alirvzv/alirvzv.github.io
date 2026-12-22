"""Phase 969: release checklist validator (releasechecklist).

Two modes: one argument lists which of the twelve canonical
release items are done and reports what is missing; two arguments
validate a custom item list against a done mask.  Ready means
every item is done, never a rounded-up percentage.
"""

_CANONICAL = [
    ("tests", "همهٔ تست‌ها سبز"),
    ("docs", "مستندات به‌روز"),
    ("changelog", "دفتر تغییرات نوشته‌شده"),
    ("version", "نسخه افزایش‌یافته"),
    ("wheel", "بستهٔ wheel ساخته و راستی‌آزمایی‌شده"),
    ("install", "اسکریپت نصب آزموده‌شده"),
    ("license", "پروانهٔ انتشار بررسی‌شده"),
    ("readme", "README به‌روز"),
    ("examples", "مثال‌های راهنما اجراشده"),
    ("compat", "سازگاری متلب وارسی‌شده"),
    ("backup", "پشتیبان انتشار پیشین"),
    ("tag", "برچسب نسخه آماده"),
]


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]
    multi_out = H["multi_out"]
    StructArray = H["StructArray"]
    CellArray = H["CellArray"]
    StringArray = H["StringArray"]

    def num(x):
        return np.array([[float(x)]])

    def texts(value, label):
        text = H["text_of"](value)
        if text is not None:
            return [text]
        if isinstance(value, CellArray):
            out = []
            for item in value.flat_column_major():
                item_text = H["text_of"](item)
                if item_text is None:
                    raise EvalError(
                        f"releasechecklist: {label} فهرست متنی است")
                out.append(item_text)
            return out
        if isinstance(value, StringArray):
            return list(value.flat_column_major())
        raise EvalError(
            f"releasechecklist: {label} فهرست متنی است")

    def releasechecklist(it, a):
        if not 1 <= len(a) <= 2:
            raise EvalError(
                "releasechecklist یک یا دو ورودی می‌خواهد: "
                "[pct, info] = releasechecklist(doneKeys)")
        if len(a) == 1:
            done_keys = texts(a[0], "doneKeys")
            canonical_keys = [k for k, _ in _CANONICAL]
            unknown = [k for k in done_keys
                       if k not in canonical_keys]
            if unknown:
                raise EvalError(
                    "releasechecklist: کلید ناشناخته: "
                    + ", ".join(unknown[:5])
                    + "؛ کلیدها: " + ", ".join(canonical_keys))
            if len(done_keys) != len(set(done_keys)):
                raise EvalError(
                    "releasechecklist: کلید تکراری است")
            items = canonical_keys
            done = [k for k in items if k in set(done_keys)]
            missing = [k for k in items if k not in set(done_keys)]
            labels = dict(_CANONICAL)
            missing_labels = [labels[k] for k in missing]
        else:
            items = texts(a[0], "items")
            if not items:
                raise EvalError(
                    "releasechecklist: فهرست موردها تهی است")
            if len(items) != len(set(items)):
                raise EvalError(
                    "releasechecklist: مورد تکراری است")
            if H["text_of"](a[1]) is not None:
                raise EvalError(
                    "releasechecklist: نقاب انجام عددی است")
            arr = H["as_array"](a[1])
            if np.iscomplexobj(arr):
                raise EvalError(
                    "releasechecklist: نقاب انجام حقیقی است")
            mask = np.asarray(arr, dtype=float).ravel()
            if mask.size != len(items):
                raise EvalError(
                    "releasechecklist: نقاب هم‌طول موردها است")
            if not np.all(np.isin(mask, [0.0, 1.0])):
                raise EvalError(
                    "releasechecklist: نقاب فقط صفر و یک دارد")
            done = [item for item, m in zip(items, mask) if m == 1]
            missing = [item for item, m in zip(items, mask)
                       if m == 0]
            missing_labels = list(missing)
        pct = 100.0 * len(done) / len(items) if items else 100.0
        fields = ["ready", "done", "missing", "missingLabels",
                  "nDone", "nTotal"]
        row = {
            "ready": num(1 if not missing else 0),
            "done": CellArray([[d] for d in done]),
            "missing": CellArray([[m] for m in missing]),
            "missingLabels": CellArray(
                [[m] for m in missing_labels]),
            "nDone": num(len(done)),
            "nTotal": num(len(items)),
        }
        info = StructArray(fields, [[row]])
        return multi_out(it, [num(pct), info])

    return {
        "releasechecklist": (
            releasechecklist,
            "[pct, info] = releasechecklist(doneKeys)\n"
            "اعتبارسنج چک‌لیست انتشار: با یک ورودی می‌گوید کدام "
            "یک از دوازده مورد متعارف انتشار (تست، مستندات، دفتر "
            "تغییرات، نسخه، wheel، نصب، پروانه، README، مثال‌ها، "
            "سازگاری، پشتیبان و برچسب) انجام شده و چه مانده است؛ "
            "با دو ورودی فهرست سفارشی را با نقاب صفر و یک "
            "می‌سنجد. آماده یعنی همه انجام شده، نه درصد گرد‌شده.\n"
            "مثال: [pct, info] = releasechecklist({'tests', 'docs', 'changelog'})",
            (-1, 2), "ابزار توسعه"),
    }
