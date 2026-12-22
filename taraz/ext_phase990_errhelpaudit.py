"""Phase 990: error-message and help completeness audit
(errhelpaudit).

Two audits in one score.  Help: every registered builtin
(or a named subset) is checked for a signature line naming
the function, a description of at least ten characters and
an example line that actually calls the function -- the
full three-part shape.  Errors: six broken scripts are run
and each raised message must be non-empty Persian.  The
score is 0.7 * pctThreePart + 0.3 * pctErrorPersian.
"""

_PROBES = [
    "x = nosuchfn123(1);",
    "A = [1 2]; x = A(5);",
    "A = [1 2; 3 4]; B = [1 2 3]; C = A + B;",
    "x = [1 2;",
    "x = sqrt('abc');",
    "A = [1 2; 3 4]; x = A \\ [1; 2; 3];",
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
                        "errhelpaudit: نام‌ها فهرست متنی‌اند")
                out.append(item_text)
            return out
        if isinstance(value, StringArray):
            return list(value.flat_column_major())
        raise EvalError("errhelpaudit: نام‌ها فهرست متنی‌اند")

    def has_persian(text):
        return any("\u0600" <= ch <= "\u06ff" for ch in text)

    def errhelpaudit(it, a):
        if len(a) > 1:
            raise EvalError(
                "errhelpaudit حداکثر یک ورودی می‌خواهد: "
                "[score, info] = errhelpaudit({'zeros', 'ones'})")
        import mr
        help_map = mr.BUILTIN_HELP
        if a:
            names = texts(a[0])
            if not names:
                raise EvalError(
                    "errhelpaudit: فهرست نام‌ها تهی است")
            unknown = [n for n in names if n not in help_map]
            if unknown:
                raise EvalError(
                    "errhelpaudit: تابع ناشناخته: "
                    + ", ".join(unknown[:5]))
            names = list(dict.fromkeys(names))
        else:
            names = sorted(help_map)
        n_sig = n_desc = n_example = n_calls = n_three = 0
        desc_total = 0
        missing = []
        for name in names:
            lines = [ln.strip()
                     for ln in str(help_map[name]).split("\n")]
            signature = lines[0] if lines else ""
            has_sig = name in signature and "(" in signature \
                and ")" in signature
            example_lines = [ln for ln in lines
                             if ln.startswith("مثال:")]
            has_example = bool(example_lines)
            example_calls = any(name + "(" in ln
                                for ln in example_lines)
            description = " ".join(
                ln for ln in lines[1:]
                if ln and not ln.startswith("مثال:"))
            has_desc = len(description) >= 10
            n_sig += 1 if has_sig else 0
            n_desc += 1 if has_desc else 0
            n_example += 1 if has_example else 0
            n_calls += 1 if example_calls else 0
            three = has_sig and has_desc and example_calls
            n_three += 1 if three else 0
            desc_total += len(description)
            if not has_example:
                missing.append(name)
        messages = []
        n_persian = 0
        for probe in _PROBES:
            try:
                mr.run_source(probe)
                message = ""
            except Exception as exc:
                message = str(exc)
            messages.append(message)
            if message and has_persian(message):
                n_persian += 1
        total = len(names)
        pct_three = 100.0 * n_three / total if total else 100.0
        pct_error = 100.0 * n_persian / len(_PROBES)
        score = 0.7 * pct_three + 0.3 * pct_error
        fields = ["total", "pctSignature", "pctDescription",
                  "pctExample", "pctExampleCallsFn",
                  "pctThreePart", "avgDescChars",
                  "missingExample", "nMissingExample",
                  "nErrorProbes", "nErrorPersian",
                  "pctErrorPersian", "errorMessages"]
        row = {
            "total": num(total),
            "pctSignature": num(
                100.0 * n_sig / total if total else 100.0),
            "pctDescription": num(
                100.0 * n_desc / total if total else 100.0),
            "pctExample": num(
                100.0 * n_example / total if total else 100.0),
            "pctExampleCallsFn": num(
                100.0 * n_calls / total if total else 100.0),
            "pctThreePart": num(pct_three),
            "avgDescChars": num(
                desc_total / total if total else 0.0),
            "missingExample": CellArray(
                [[m] for m in missing[:100]]),
            "nMissingExample": num(len(missing)),
            "nErrorProbes": num(len(_PROBES)),
            "nErrorPersian": num(n_persian),
            "pctErrorPersian": num(pct_error),
            "errorMessages": CellArray(
                [[m] for m in messages]),
        }
        info = StructArray(fields, [[row]])
        return multi_out(it, [num(score), info])

    return {
        "errhelpaudit": (
            errhelpaudit,
            "[score, info] = errhelpaudit(names)\n"
            "ممیزی پیام‌های خطا و کامل‌بودن help در یک امتیاز: "
            "هر تابع ثبت‌شده (یا زیرمجموعهٔ نام‌برده) برای خط "
            "امضای نام‌برندهٔ تابع، توضیح دست‌کم ده نویسه و خط "
            "مثالی که واقعاً همان تابع را فرا می‌خواند وارسی "
            "می‌شود (قالب کامل سه‌بخشی) و شش اسکریپت شکسته اجرا "
            "می‌شود تا پیام خطای هر یک ناتهی و فارسی باشد. "
            "امتیاز 0.7 برابر سهم سه‌بخشی به‌علاوهٔ 0.3 برابر "
            "سهم خطای فارسی است و info همهٔ سهم‌ها، نام‌های "
            "بی‌مثال و متن پیام‌ها را دارد.\n"
            "مثال: [score, info] = errhelpaudit({'zeros', 'ones'})",
            (-1, 2), "ابزار توسعه"),
    }
