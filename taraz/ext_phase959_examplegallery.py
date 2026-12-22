"""Phase 959: help-example gallery runner (examplegallery).

Runs the worked example from each named function's help text in a
fresh interpreter and reports pass / fail / unknown / no-example
per function, with the first line of any error.  This is the
executable proof that documented examples still run; the batch is
capped at 50 names so a gallery run stays bounded.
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

    def texts(value):
        text = H["text_of"](value)
        if text is not None:
            return [text]
        if isinstance(value, CellArray):
            out = []
            for item in value.flat_column_major():
                item_text = H["text_of"](item)
                if item_text is None:
                    raise EvalError(
                        "examplegallery: نام‌ها فهرست متنی‌اند")
                out.append(item_text)
            return out
        if isinstance(value, StringArray):
            return list(value.flat_column_major())
        raise EvalError(
            "examplegallery: نام یا فهرست نام‌ها ورودی است")

    def examplegallery(it, a):
        if len(a) != 1:
            raise EvalError(
                "examplegallery یک ورودی می‌خواهد: "
                "[passed, info] = examplegallery({'zeros', 'ones'})")
        names = texts(a[0])
        if not names:
            raise EvalError("examplegallery: فهرست نام‌ها تهی است")
        if len(names) > 50:
            raise EvalError(
                "examplegallery: حداکثر ۵۰ مثال در هر اجرا")
        import mr
        statuses = []
        errors = []
        passed = 0
        for name in names:
            help_text = mr.BUILTIN_HELP.get(name)
            if help_text is None:
                statuses.append("unknown")
                errors.append("تابع ناشناخته است")
                continue
            example = ""
            for line in str(help_text).split("\n"):
                if line.strip().startswith("مثال:"):
                    example = line.strip()[len("مثال:"):].strip()
                    break
            if not example:
                statuses.append("no-example")
                errors.append("راهنما مثال ندارد")
                continue
            if "examplegallery" in example:
                statuses.append("skipped")
                errors.append("مثال خود گالری اجرا نمی‌شود")
                continue
            try:
                mr.run_source(example)
            except Exception as exc:  # gallery reports, never dies
                statuses.append("failed")
                errors.append(str(exc).split("\n")[0][:200])
            else:
                statuses.append("passed")
                errors.append("")
                passed += 1
        fields = ["names", "status", "errors", "n", "nPassed",
                  "nFailed", "passRate"]
        row = {
            "names": CellArray([[n] for n in names]),
            "status": CellArray([[s] for s in statuses]),
            "errors": CellArray([[e] for e in errors]),
            "n": num(len(names)),
            "nPassed": num(passed),
            "nFailed": num(len(names) - passed),
            "passRate": num(passed / len(names)),
        }
        info = StructArray(fields, [[row]])
        return multi_out(it, [num(passed), info])

    return {
        "examplegallery": (
            examplegallery,
            "[passed, info] = examplegallery(names)\n"
            "مثال راهنمای هر تابع نام‌برده را در مفسر تازه اجرا "
            "می‌کند و وضعیت هر یک را گزارش می‌دهد: passed یا failed "
            "یا unknown یا no-example، با خط نخست خطا. این اثبات "
            "اجراشدنی است که مثال‌های مستندات هنوز کار می‌کنند؛ "
            "هر اجرا حداکثر ۵۰ نام می‌گیرد تا کران‌دار بماند.\n"
            "مثال: [passed, info] = examplegallery({'zeros', 'ones'})",
            (-1, 2), "ابزار توسعه"),
    }
