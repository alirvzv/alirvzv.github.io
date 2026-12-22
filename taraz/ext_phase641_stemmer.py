"""Phase 641: stemming (stemmer).

English: the Porter (1980) suffix-stripping algorithm, steps 1a-5b
with the measure m.  Persian: a light stemmer stripping the verb
prefixes می‌/نمی‌/خواه and nominal suffixes (ها، های، هایی، گان،
یان، ان، ات، تر، ترین، ی نسبت، ضمایر ملکی) with a minimum-stem
guard and an exception list so ایران/تهران survive intact.
Language is detected per word from its script unless forced.
Input may be one word, a sentence (each word stemmed, punctuation
dropped) or a cellstr (cellstr back).
"""
import re

_WORD = re.compile(r"[^\W\d_]+(?:['’\-‌][^\W\d_]+)*", re.UNICODE)
_FA_EXCEPTIONS = {"ایران", "تهران", "جهان", "انسان", "زمان", "مکان",
                  "زبان", "آسمان", "داستان", "استان", "دوستان",
                  "میدان", "خیابان", "سازمان", "درمان", "فرمان",
                  "قهرمان", "مهمان", "جوان", "روان", "توان", "نشان"}


def _cons(w, i):
    c = w[i]
    if c in "aeiou":
        return False
    if c == "y":
        return not _cons(w, i - 1) if i > 0 else True
    return True


def _measure(w):
    n, i, length = 0, 0, len(w)
    while i < length and _cons(w, i):
        i += 1
    while i < length:
        while i < length and not _cons(w, i):
            i += 1
        if i >= length:
            break
        n += 1
        while i < length and _cons(w, i):
            i += 1
    return n


def _has_vowel(w):
    return any(not _cons(w, i) for i in range(len(w)))


def _double_cons(w):
    return len(w) >= 2 and w[-1] == w[-2] and _cons(w, len(w) - 1)


def _cvc(w):
    return (len(w) >= 3 and _cons(w, len(w) - 3)
            and not _cons(w, len(w) - 2) and _cons(w, len(w) - 1)
            and w[-1] not in "wxy")


def _porter(w):
    if len(w) <= 2:
        return w
    # Step 1a
    if w.endswith("sses"):
        w = w[:-2]
    elif w.endswith("ies"):
        w = w[:-2]
    elif w.endswith("ss"):
        pass
    elif w.endswith("s"):
        w = w[:-1]
    # Step 1b
    flag = False
    if w.endswith("eed"):
        if _measure(w[:-3]) > 0:
            w = w[:-1]
    else:
        if w.endswith("ed") and _has_vowel(w[:-2]):
            w, flag = w[:-2], True
        elif w.endswith("ing") and _has_vowel(w[:-3]):
            w, flag = w[:-3], True
        if flag:
            if w.endswith(("at", "bl", "iz")):
                w += "e"
            elif _double_cons(w) and w[-1] not in "lsz":
                w = w[:-1]
            elif _measure(w) == 1 and _cvc(w):
                w += "e"
    # Step 1c
    if w.endswith("y") and _has_vowel(w[:-1]):
        w = w[:-1] + "i"
    # Step 2
    step2 = [("ational", "ate"), ("tional", "tion"), ("enci", "ence"),
             ("anci", "ance"), ("izer", "ize"), ("bli", "ble"),
             ("alli", "al"), ("entli", "ent"), ("eli", "e"),
             ("ousli", "ous"), ("ization", "ize"), ("ation", "ate"),
             ("ator", "ate"), ("alism", "al"), ("iveness", "ive"),
             ("fulness", "ful"), ("ousness", "ous"), ("aliti", "al"),
             ("iviti", "ive"), ("biliti", "ble"), ("logi", "log")]
    for suffix, repl in step2:
        if w.endswith(suffix):
            stem = w[:-len(suffix)]
            if _measure(stem) > 0:
                w = stem + repl
            break
    # Step 3
    step3 = [("icate", "ic"), ("ative", ""), ("alize", "al"),
             ("iciti", "ic"), ("ical", "ic"), ("ful", ""),
             ("ness", "")]
    for suffix, repl in step3:
        if w.endswith(suffix):
            stem = w[:-len(suffix)]
            if _measure(stem) > 0:
                w = stem + repl
            break
    # Step 4
    step4 = ["al", "ance", "ence", "er", "ic", "able", "ible", "ant",
             "ement", "ment", "ent", "ion", "ism", "ate", "iti",
             "ous", "ive", "ize", "ou"]
    for suffix in sorted(step4, key=len, reverse=True):
        if w.endswith(suffix):
            stem = w[:-len(suffix)]
            if suffix == "ion" and not (stem and stem[-1] in "st"):
                break
            if _measure(stem) > 1:
                w = stem
            break
    # Step 5a
    if w.endswith("e"):
        stem = w[:-1]
        m = _measure(stem)
        if m > 1 or (m == 1 and not _cvc(stem)):
            w = stem
    # Step 5b
    if _measure(w) > 1 and _double_cons(w) and w.endswith("l"):
        w = w[:-1]
    return w


_FA_SUFFIXES = ["هایی", "های", "ترین", "گان", "یان", "ها", "تر",
                "مان", "تان", "شان", "ات", "ان", "ام", "اش", "ی"]


def _persian(w):
    if w in _FA_EXCEPTIONS:
        return w
    for prefix in ("نمی‌", "می‌", "خواه"):
        if w.startswith(prefix) and len(w) - len(prefix) >= 3:
            w = w[len(prefix):]
            break
    changed = True
    while changed:
        changed = False
        for suffix in _FA_SUFFIXES:
            if w.endswith(suffix) and len(w) - len(suffix) >= 3 \
                    and w not in _FA_EXCEPTIONS:
                w = w[:-len(suffix)].rstrip("‌")
                changed = True
                break
    return w.rstrip("‌")


def _is_fa(word):
    return any("؀" <= c <= "ۿ" for c in word)


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]
    multi_out = H["multi_out"]
    CellArray = H["CellArray"]
    StructArray = H["StructArray"]

    def num(x):
        return np.array([[float(x)]])

    def stemmer(it, a):
        if not 1 <= len(a) <= 2:
            raise EvalError("stemmer یک یا دو ورودی می‌خواهد: "
                            "[stemmed, info] = stemmer(text, 'fa')")
        lang = "auto"
        if len(a) == 2:
            t = H["text_of"](a[1])
            if t is None or t.strip().lower() not in (
                    "auto", "en", "fa", "english", "persian"):
                raise EvalError("stemmer: زبان یکی از 'auto' و 'en' "
                                "و 'fa' است")
            lang = {"english": "en", "persian": "fa"}.get(
                t.strip().lower(), t.strip().lower())

        def stem_word(w):
            w = w.lower().replace("ي", "ی").replace("ك", "ک")
            use_fa = lang == "fa" or (lang == "auto" and _is_fa(w))
            return _persian(w) if use_fa else _porter(w), use_fa

        v = a[0]
        if isinstance(v, (CellArray, H["StringArray"])):
            items = v.flat_column_major()
            words = []
            for item in items:
                t = H["text_of"](item)
                if t is None:
                    raise EvalError("stemmer: هر عضو cellstr رشته است")
                words.append(t)
            stems, fa_count = [], 0
            for w in words:
                s, is_fa = stem_word(w)
                stems.append(s)
                fa_count += is_fa
            result = CellArray([stems])
            total = len(words)
        else:
            text = H["text_of"](v)
            if text is None:
                raise EvalError("stemmer: ورودی رشته یا cellstr است")
            if len(text) > 1_000_000:
                raise EvalError("stemmer: متن بیش از یک میلیون نویسه است")
            words = _WORD.findall(text)
            if not words:
                raise EvalError("stemmer: متن هیچ واژه‌ای ندارد")
            stems, fa_count = [], 0
            for w in words:
                s, is_fa = stem_word(w)
                stems.append(s)
                fa_count += is_fa
            result = " ".join(stems)
            total = len(words)
        info = StructArray(
            ["wordCount", "persianWords", "englishWords"],
            [[{"wordCount": num(total),
               "persianWords": num(fa_count),
               "englishWords": num(total - fa_count)}]])
        return multi_out(it, [result, info])

    return {"stemmer": (
        stemmer,
        "[stemmed, info] = stemmer(text, lang)\n"
        "ریشه‌یابی: انگلیسی با الگوریتم Porter (گام‌های 1a تا 5b) و "
        "فارسی با ریشه‌یاب سبک (پیشوندهای می‌/نمی‌ و پسوندهای ها، "
        "گان، ترین، ضمایر ملکی) با نگهبان کمینهٔ ریشه و استثناهایی "
        "چون ایران و تهران. زبان هر واژه از خطش شناخته می‌شود مگر "
        "lang با 'en' یا 'fa' داده شود؛ ورودی cellstr خروجی cellstr "
        "می‌دهد.\n"
        "مثال: stemmer('running cats relational')",
        (-1, 2), "متن و رشته")}
