"""Phase 367: string extraction/padding (contains/replace/split exist).

extractBetween/extractAfter/extractBefore, insertAfter/insertBefore,
pad and reverse. Input may be char, a string scalar/array or a cell
array of text; the output keeps the same kind and shape. A boundary
that is not found yields '' (extraction) or the unchanged text
(insertion), never an error.
"""


def register(H):
    EvalError = H["EvalError"]
    CellArray = H["CellArray"]
    StringArray = H["StringArray"]

    def texts(a, name):
        """Return (grid of str, rebuild(grid)->value)."""
        t = H["text_of"](a)
        if t is not None:
            if isinstance(a, StringArray):
                return [[t]], lambda g: StringArray(g)
            return [[t]], lambda g: g[0][0]
        if isinstance(a, StringArray):
            if any(v is None for row in a.data for v in row):
                raise EvalError(f"{name}: رشتهٔ missing پذیرفته نیست")
            return [list(r) for r in a.data], lambda g: StringArray(g)
        if isinstance(a, CellArray):
            grid = []
            for row in a.data:
                out = []
                for c in row:
                    ct = H["text_of"](c)
                    if ct is None:
                        raise EvalError(f"{name}: سلول‌ها باید رشته باشند")
                    out.append(ct)
                grid.append(out)
            return grid, lambda g: CellArray(g)
        raise EvalError(f"{name}: ورودی باید رشته یا سلول رشته‌ای باشد")

    def boundary(a, name, what):
        t = H["text_of"](a)
        if t is None or t == "":
            raise EvalError(f"{name}: {what} باید رشتهٔ ناتهی باشد")
        return t

    def map_texts(a, name, fn):
        grid, rebuild = texts(a, name)
        return rebuild([[fn(s) for s in row] for row in grid])

    def extract_between(it, a):
        if len(a) != 3:
            raise EvalError("extractBetween سه ورودی می‌خواهد: "
                            "s = extractBetween(str, start, end)")
        start = boundary(a[1], "extractBetween", "مرز آغاز")
        end = boundary(a[2], "extractBetween", "مرز پایان")

        def fn(s):
            i = s.find(start)
            if i < 0:
                return ""
            j = s.find(end, i + len(start))
            return "" if j < 0 else s[i + len(start):j]
        return map_texts(a[0], "extractBetween", fn)

    def extract_after(it, a):
        if len(a) != 2:
            raise EvalError("extractAfter دو ورودی می‌خواهد: "
                            "s = extractAfter(str, pat)")
        pat = boundary(a[1], "extractAfter", "الگو")

        def fn(s):
            i = s.find(pat)
            return "" if i < 0 else s[i + len(pat):]
        return map_texts(a[0], "extractAfter", fn)

    def extract_before(it, a):
        if len(a) != 2:
            raise EvalError("extractBefore دو ورودی می‌خواهد: "
                            "s = extractBefore(str, pat)")
        pat = boundary(a[1], "extractBefore", "الگو")

        def fn(s):
            i = s.find(pat)
            return "" if i < 0 else s[:i]
        return map_texts(a[0], "extractBefore", fn)

    def insert(after):
        name = "insertAfter" if after else "insertBefore"

        def fn(it, a):
            if len(a) != 3:
                raise EvalError(f"{name} سه ورودی می‌خواهد: "
                                f"s = {name}(str, pat, new)")
            pat = boundary(a[1], name, "الگو")
            new = H["text_of"](a[2])
            if new is None:
                raise EvalError(f"{name}: متن تازه باید رشته باشد")

            def one(s):
                i = s.find(pat)
                if i < 0:
                    return s
                at = i + len(pat) if after else i
                return s[:at] + new + s[at:]
            return map_texts(a[0], name, one)
        return fn

    def pad(it, a):
        if len(a) not in (2, 3):
            raise EvalError("pad دو یا سه ورودی می‌خواهد: "
                            "s = pad(str, width, 'left')")
        try:
            w = float(H["scalar"](a[1]))
        except EvalError:
            raise EvalError("pad: پهنا باید عدد صحیح نامنفی باشد") \
                from None
        if w != int(w) or w < 0:
            raise EvalError("pad: پهنا باید عدد صحیح نامنفی باشد")
        side = "right"
        if len(a) == 3:
            t = H["text_of"](a[2])
            if t is None or t.strip().lower() not in \
                    ("left", "right", "both"):
                raise EvalError("pad: سمت یکی از 'left'، 'right'، "
                                "'both' است")
            side = t.strip().lower()

        def fn(s):
            missing = int(w) - len(s)
            if missing <= 0:
                return s
            if side == "right":
                return s + " " * missing
            if side == "left":
                return " " * missing + s
            left = missing // 2
            return " " * left + s + " " * (missing - left)
        return map_texts(a[0], "pad", fn)

    def reverse(it, a):
        if len(a) != 1:
            raise EvalError("reverse یک ورودی می‌خواهد: s = reverse(str)")
        return map_texts(a[0], "reverse", lambda s: s[::-1])

    cat = "متن و رشته"
    note = " ورودی سلول رشته‌ای هم پذیرفته است و همان شکل برمی‌گردد."
    return {
        "extractBetween": (extract_between,
                           "s = extractBetween(str, start, end)\n"
                           "متن میان نخستین start و end پس از آن؛ اگر مرزی "
                           "یافت نشود رشتهٔ تهی است." + note + "\n"
                           "مثال: s = extractBetween('a[42]b', '[', ']')",
                           (3, 1), cat),
        "extractAfter": (extract_after,
                         "s = extractAfter(str, pat)\n"
                         "متن پس از نخستین pat؛ اگر یافت نشود رشتهٔ تهی "
                         "است." + note + "\n"
                         "مثال: s = extractAfter('key=value', '=')",
                         (2, 1), cat),
        "extractBefore": (extract_before,
                          "s = extractBefore(str, pat)\n"
                          "متن پیش از نخستین pat؛ اگر یافت نشود رشتهٔ تهی "
                          "است." + note + "\n"
                          "مثال: s = extractBefore('key=value', '=')",
                          (2, 1), cat),
        "insertAfter": (insert(True),
                        "s = insertAfter(str, pat, new)\n"
                        "درج new پس از نخستین pat؛ اگر pat یافت نشود متن "
                        "دست‌نخورده برمی‌گردد." + note + "\n"
                        "مثال: s = insertAfter('ab', 'a', 'X')",
                        (3, 1), cat),
        "insertBefore": (insert(False),
                         "s = insertBefore(str, pat, new)\n"
                         "درج new پیش از نخستین pat؛ اگر pat یافت نشود متن "
                         "دست‌نخورده برمی‌گردد." + note + "\n"
                         "مثال: s = insertBefore('ab', 'b', 'X')",
                         (3, 1), cat),
        "pad": (pad,
                "s = pad(str, width, side)\n"
                "پرکردن با فاصله تا پهنای width؛ side پیش‌فرض 'right' و "
                "'left' و 'both' هم هست. متن بلندتر دست‌نخورده می‌ماند."
                + note + "\n"
                "مثال: s = pad('42', 5, 'left')",
                (-1, 1), cat),
        "reverse": (reverse,
                    "s = reverse(str)\n"
                    "وارونهٔ نویسه‌به‌نویسهٔ رشته." + note + "\n"
                    "مثال: s = reverse('abc')",
                    (1, 1), cat),
    }
