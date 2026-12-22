"""Phase 631: text tokenization (tokenize).

Unicode-aware tokenizer for Latin and Persian/Arabic text.  Word mode
keeps ZWNJ-joined Persian compounds (می‌شود) and apostrophe/hyphen
compounds (don't, well-known) as single tokens, numbers keep their
decimal part (3.14, ۱۲٫۵), and every punctuation mark is its own
token.  Sentence mode splits on terminal punctuation (including ؟
and …) with abbreviation protection (Dr., e.g.).  N-gram mode slides
a window over the word tokens.  Arabic ي/ك are normalized to Persian
ی/ک so downstream vocabulary work sees one spelling.
"""
import re

_MAX_CHARS = 1_000_000
_WORD = re.compile(
    r"\d+(?:[.,٫]\d+)?"                    # number with decimals
    r"|[^\W\d_]+(?:['’\-‌][^\W\d_]+)*"    # word / ZWNJ compound
    r"|[^\s]",                               # any other single char
    re.UNICODE)
_PURE_WORD = re.compile(r"[^\W\d_]+(?:['’\-‌][^\W\d_]+)*", re.UNICODE)
_ABBREV = {"dr", "mr", "mrs", "ms", "prof", "sr", "jr", "st", "vs",
           "etc", "e.g", "i.e", "u.s", "u.k", "ph.d", "m.d"}
_SENT_END = re.compile(r"[.!?؟…]+[\"'»”’)\]]*")


def _normalize(text):
    return text.replace("ي", "ی").replace("ك", "ک").replace("ۀ", "هٔ")


def _kind(tok):
    if _PURE_WORD.fullmatch(tok):
        return "word"
    if tok[0].isdigit():
        return "number"
    return "punct"


def _sentences(text):
    out, start = [], 0
    for m in _SENT_END.finditer(text):
        before = text[start:m.start()].rstrip()
        last = before.rsplit(None, 1)[-1].lower() if before else ""
        if m.group(0).startswith(".") and last in _ABBREV:
            continue
        # A period between digits is a decimal point, not an ending.
        if (m.group(0).startswith(".") and m.start() > 0
                and text[m.start() - 1].isdigit()
                and m.end() < len(text) and text[m.end()].isdigit()):
            continue
        piece = text[start:m.end()].strip()
        if piece:
            out.append(piece)
        start = m.end()
    tail = text[start:].strip()
    if tail:
        out.append(tail)
    return out


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]
    multi_out = H["multi_out"]
    CellArray = H["CellArray"]
    StructArray = H["StructArray"]

    def num(x):
        return np.array([[float(x)]])

    def tokenize(it, a):
        if not 1 <= len(a) <= 3:
            raise EvalError("tokenize یک تا سه ورودی می‌خواهد: "
                            "[tokens, info] = tokenize(text, 'word')")
        text = H["text_of"](a[0])
        if text is None:
            raise EvalError("tokenize: ورودی نخست باید رشتهٔ متنی باشد")
        if len(text) > _MAX_CHARS:
            raise EvalError("tokenize: متن بیش از یک میلیون نویسه است")
        mode = "word"
        if len(a) >= 2:
            m = H["text_of"](a[1])
            if m is None or m.strip().lower() not in (
                    "word", "sentence", "ngram"):
                raise EvalError("tokenize: حالت یکی از 'word' و "
                                "'sentence' و 'ngram' است")
            mode = m.strip().lower()
        n = 2
        if len(a) == 3:
            if mode != "ngram":
                raise EvalError("tokenize: ورودی سوم (n) فقط در حالت "
                                "'ngram' معنا دارد")
            try:
                n = int(H["scalar"](a[2]))
            except EvalError:
                raise EvalError("tokenize: n باید عدد صحیح باشد") from None
            if not 1 <= n <= 8:
                raise EvalError("tokenize: n میان 1 و 8 است")
        text = _normalize(text)
        if mode == "sentence":
            tokens = _sentences(text)
        elif mode == "ngram":
            words = [t for t in _WORD.findall(text)
                     if _kind(t) == "word"]
            tokens = [" ".join(words[i:i + n])
                      for i in range(len(words) - n + 1)]
        else:
            tokens = _WORD.findall(text)
        kinds = [_kind(t) if mode == "word" else
                 ("sentence" if mode == "sentence" else "ngram")
                 for t in tokens]
        fields = ["count", "uniqueCount", "wordCount", "numberCount",
                  "punctCount", "avgLength", "mode"]
        row = {
            "count": num(len(tokens)),
            "uniqueCount": num(len({t.lower() for t in tokens})),
            "wordCount": num(kinds.count("word")),
            "numberCount": num(kinds.count("number")),
            "punctCount": num(kinds.count("punct")),
            "avgLength": num(sum(len(t) for t in tokens) / len(tokens)
                             if tokens else 0),
            "mode": mode,
        }
        info = StructArray(fields, [[row]])
        cell = CellArray([tokens]) if tokens else CellArray([[]])
        return multi_out(it, [cell, info])

    return {"tokenize": (
        tokenize,
        "[tokens, info] = tokenize(text, mode, n)\n"
        "توکن‌سازی متن فارسی و انگلیسی: حالت 'word' (پیش‌فرض) واژه‌ها "
        "را با نیم‌فاصله و آپاستروف یکپارچه نگه می‌دارد، عدد اعشاری را "
        "نمی‌شکند و هر نشانهٔ نگارشی را جدا می‌کند؛ 'sentence' جمله‌ها "
        "را با حفاظت از اختصارهایی چون Dr. جدا می‌کند؛ 'ngram' با n "
        "پنجرهٔ لغزان روی واژه‌ها می‌سازد. info شمار توکن یکتا و "
        "گونه‌های واژه/عدد/نشانه را دارد.\n"
        "مثال: [tokens, info] = tokenize('سلام دنیا! قیمت 3.14 تومان است.')",
        (-1, 2), "متن و رشته")}
