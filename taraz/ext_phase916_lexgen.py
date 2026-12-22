"""Phase 916: lexer generator (lexgen).

A scanner is generated from a rule specification
'NAME:regex;NAME:regex;...' and run over a text.  At each position
the longest match wins; ties go to the earliest rule (the classic
lex rule).  Whitespace between tokens is skipped and counted.
A rule named SKIP matches and discards (e.g. comments).  Positions
are 1-based, inclusive.  An unmatched character is an error naming
its position, never a silent skip.
"""
import re


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]
    multi_out = H["multi_out"]
    StructArray = H["StructArray"]
    CellArray = H["CellArray"]

    def num(x):
        return np.array([[float(x)]])

    def text(value, name):
        t = H["text_of"](value)
        if t is None:
            raise EvalError(f"lexgen: {name} رشته است")
        return t

    def lexgen(it, a):
        if len(a) != 2:
            raise EvalError(
                "lexgen دو ورودی می‌خواهد: "
                "[n, info] = lexgen(spec, text)")
        spec = text(a[0], "spec")
        src = text(a[1], "text")
        if len(src) > 100000:
            raise EvalError("lexgen: متن بیش از اندازه است")
        rules = []
        seen = set()
        for chunk in spec.split(";"):
            chunk = chunk.strip()
            if not chunk:
                continue
            name, sep, pat = chunk.partition(":")
            name = name.strip()
            pat = pat.strip()
            if not sep or not re.fullmatch(r"[A-Za-z][A-Za-z0-9_]*", name):
                raise EvalError(
                    f"lexgen: قاعدهٔ نامعتبر «{chunk}»؛ صورت آن "
                    "NAME:regex است")
            if name in seen:
                raise EvalError(f"lexgen: نام قاعده تکراری است: {name}")
            if not pat:
                raise EvalError(f"lexgen: الگوی قاعدهٔ {name} تهی است")
            seen.add(name)
            try:
                rx = re.compile(pat)
            except re.error as exc:
                raise EvalError(
                    f"lexgen: الگوی قاعدهٔ {name} نامعتبر است: {exc}")
            if rx.match("") is not None:
                raise EvalError(
                    f"lexgen: الگوی قاعدهٔ {name} رشتهٔ تهی را "
                    "می‌پذیرد و واژه‌کاو را به حلقه می‌اندازد")
            rules.append((name, rx))
        if not rules:
            raise EvalError("lexgen: دست‌کم یک قاعده لازم است")
        if len(rules) > 200:
            raise EvalError("lexgen: قاعده‌ها بیش از اندازه‌اند")
        kinds, lexemes, starts, ends = [], [], [], []
        skipped_ws = 0
        discarded = 0
        pos = 0
        steps = 0
        while pos < len(src):
            steps += 1
            if steps > len(src) + 1:
                raise EvalError("lexgen: گام‌ها از سقف گذشت")
            if src[pos] in " \t\r\n":
                skipped_ws += 1
                pos += 1
                continue
            best = None  # (length, -rule index, name, lexeme)
            for idx, (name, rx) in enumerate(rules):
                m = rx.match(src, pos)
                if m is not None and m.end() > pos:
                    cand = (m.end() - pos, -idx, name, m.group(0))
                    if best is None or cand[:2] > best[:2]:
                        best = cand
            if best is None:
                raise EvalError(
                    f"lexgen: نویسهٔ «{src[pos]}» در جایگاه "
                    f"{pos + 1} با هیچ قاعده‌ای نمی‌خواند")
            length, _neg, name, lexeme = best
            if name == "SKIP":
                discarded += 1
            else:
                kinds.append(name)
                lexemes.append(lexeme)
                starts.append(pos + 1)
                ends.append(pos + length)
            pos += length
        fields = ["kinds", "lexemes", "starts", "ends", "nTokens",
                  "nRules", "skippedWhitespace", "discarded", "textLength"]
        row = {
            "kinds": CellArray([kinds]) if kinds else CellArray([]),
            "lexemes": CellArray([lexemes]) if lexemes else CellArray([]),
            "starts": np.array([starts], dtype=float)
                      if starts else np.zeros((1, 0)),
            "ends": np.array([ends], dtype=float)
                    if ends else np.zeros((1, 0)),
            "nTokens": num(len(kinds)),
            "nRules": num(len(rules)),
            "skippedWhitespace": num(skipped_ws),
            "discarded": num(discarded),
            "textLength": num(len(src)),
        }
        info = StructArray(fields, [[row]])
        return multi_out(it, [num(len(kinds)), info])

    return {
        "lexgen": (
            lexgen,
            "[n, info] = lexgen(spec, text)\n"
            "مولد واژه‌کاو: از مشخصات قاعده‌ها به صورت "
            "«NAME:regex;NAME:regex» اسکنر می‌سازد و بر متن می‌راند. "
            "در هر جایگاه بلندترین انطباق برنده است و در تساوی "
            "قاعدهٔ زودتر؛ فاصله‌ها رد و شمرده می‌شوند و قاعدهٔ "
            "SKIP انطباقش را دور می‌اندازد (مثلاً برای توضیح). "
            "جایگاه‌ها یک‌مبنا و شامل دو سرند؛ نویسهٔ بی‌انطباق "
            "خطای صریح با جایگاهش است و الگوی پذیرندهٔ رشتهٔ تهی "
            "رد می‌شود.\n"
            "مثال: [n, info] = lexgen('NUM:[0-9]+;ID:[a-z]+;OP:[-+]', "
            "'abc 12 + x')",
            (2, 2), "جعبه‌ابزار مهندسی صنایع"),
    }
