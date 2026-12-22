"""Phase 644: advanced regular expressions (regex2).

A MATLAB-flavoured front end over Python's re engine (lookahead,
lookbehind, named groups, backreferences, non-greedy quantifiers):
modes 'match' (all matches with positions), 'tokens' (capture
groups, named groups as a struct array), 'split', 'replace'
($1 / $name backreferences) and 'test'.  Flags come as a compact
string of i/m/s/x.  Pattern and text lengths are capped and the
classic catastrophic-backtracking shape (a quantified group whose
body ends in a quantifier, e.g. (a+)+) is rejected up front, so a
hostile pattern cannot hang the session.
"""
import re

_MAX_PATTERN = 1000
_MAX_TEXT = 200000
_CATASTROPHIC = re.compile(r"\([^()]*[+*]\)[+*{]")
_FLAGMAP = {"i": re.IGNORECASE, "m": re.MULTILINE, "s": re.DOTALL,
            "x": re.VERBOSE}


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]
    multi_out = H["multi_out"]
    CellArray = H["CellArray"]
    StructArray = H["StructArray"]

    def num(x):
        return np.array([[float(x)]])

    def regex2(it, a):
        if not 2 <= len(a) <= 5:
            raise EvalError("regex2 الگو و متن و حالت و پرچم می‌خواهد: "
                            "[matches, starts, ends] = regex2(pattern, "
                            "text, 'match', 'i')")
        pattern = H["text_of"](a[0])
        text = H["text_of"](a[1])
        if pattern is None or text is None:
            raise EvalError("regex2: الگو و متن هر دو رشته‌اند")
        if len(pattern) > _MAX_PATTERN:
            raise EvalError("regex2: الگو بیش از 1000 نویسه است")
        if len(text) > _MAX_TEXT:
            raise EvalError("regex2: متن بیش از 200000 نویسه است")
        mode = "match"
        replacement = None
        flags = 0
        rest = a[2:]
        # Positional tail: [mode] [replacement] [flags], where mode
        # and flags are recognized by value.
        for item in rest:
            t = H["text_of"](item)
            if t is None:
                raise EvalError("regex2: حالت و پرچم و جایگزین رشته‌اند")
            low = t.strip().lower()
            if low in ("match", "tokens", "split", "replace", "test"):
                mode = low
            elif t and all(c in _FLAGMAP for c in low) and \
                    len(low) <= 4 and replacement is None and \
                    mode != "replace":
                for c in low:
                    flags |= _FLAGMAP[c]
            elif mode == "replace" and replacement is None:
                replacement = t
            elif t and all(c in _FLAGMAP for c in low) and len(low) <= 4:
                for c in low:
                    flags |= _FLAGMAP[c]
            else:
                raise EvalError("regex2: حالت یکی از 'match' و "
                                "'tokens' و 'split' و 'replace' و "
                                "'test' و پرچم ترکیبی از i و m و s "
                                "و x است")
        if _CATASTROPHIC.search(pattern):
            raise EvalError("regex2: الگوی بازگشت فاجعه‌بار رد شد؛ "
                            "گروه کمّیت‌دار درونی را بازنویسی کنید")
        # MATLAB named-group syntax (?<name>...) -> Python (?P<name>...)
        py_pattern = re.sub(r"\(\?<([A-Za-z_]\w*)>", r"(?P<\1>",
                            pattern)
        try:
            rx = re.compile(py_pattern, flags)
        except re.error as exc:
            raise EvalError(f"regex2: الگوی نامعتبر: {exc}") from None

        if mode == "test":
            return multi_out(it, [H["logical_scalar"](
                rx.search(text) is not None)])
        if mode == "split":
            parts = rx.split(text)
            return multi_out(it, [CellArray([parts]),
                                  num(len(parts))])
        if mode == "replace":
            if replacement is None:
                raise EvalError("regex2: حالت replace رشتهٔ جایگزین "
                                "می‌خواهد: regex2(pat, text, "
                                "'replace', '$1')")
            # $1 / $name -> Python backreference syntax.
            repl = re.sub(r"\$(\d+)", r"\\g<\1>", replacement)
            repl = re.sub(r"\$([A-Za-z_]\w*)", r"\\g<\1>", repl)
            repl = repl.replace("$$", "$")
            try:
                out, count = rx.subn(repl, text)
            except (re.error, IndexError) as exc:
                raise EvalError(f"regex2: جایگزین نامعتبر: {exc}") \
                    from None
            return multi_out(it, [out, num(count)])
        matches = list(rx.finditer(text))
        if mode == "tokens":
            if rx.groupindex:
                fields = list(rx.groupindex)
                rows = [[{f: (m.group(f) if m.group(f) is not None
                              else "")} for f in fields]
                        for m in matches]
                # StructArray wants one dict per element.
                rows = [[{f: (m.group(f) or "") for f in fields}]
                        for m in matches]
                result = StructArray(fields, rows) if rows else \
                    StructArray(fields, [])
            elif rx.groups:
                rows = [[g if g is not None else ""
                         for g in m.groups()] for m in matches]
                result = CellArray(rows) if rows else CellArray([[]])
            else:
                raise EvalError("regex2: حالت tokens گروه گیرنده "
                                "می‌خواهد، مانند '(\\d+)-(\\d+)'")
            return multi_out(it, [result, num(len(matches))])
        # match mode
        texts = [m.group(0) for m in matches]
        starts = np.array([[float(m.start() + 1) for m in matches]]) \
            if matches else np.empty((0, 0))
        ends = np.array([[float(m.end()) for m in matches]]) \
            if matches else np.empty((0, 0))
        cell = CellArray([texts]) if texts else CellArray([[]])
        return multi_out(it, [cell, starts, ends])

    return {"regex2": (
        regex2,
        "[matches, starts, ends] = regex2(pattern, text, mode, flags)\n"
        "عبارت باقاعدهٔ پیشرفته با نگاه به جلو و عقب، گروه نام‌دار و "
        "پس‌مرجع: حالت 'match' همهٔ تطابق‌ها با جای یک‌مبنا، 'tokens' "
        "گروه‌های گیرنده (نام‌دارها آرایهٔ ساختار)، 'split' برش، "
        "'replace' با جایگزین $1 و $name و 'test' آزمون منطقی است؛ "
        "پرچم‌ها ترکیبی از i و m و s و x. الگوی بازگشت فاجعه‌بار "
        "پیشاپیش رد می‌شود.\n"
        "مثال: [matches, starts] = regex2('(?<word>[a-z]+)(?=ing)', "
        "'running jumping', 'tokens')",
        (-1, 3), "متن و رشته")}
