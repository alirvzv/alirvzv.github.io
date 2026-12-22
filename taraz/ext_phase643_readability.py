"""Phase 643: readability indices (readability).

The standard English readability suite from one pass over the text:
Flesch Reading Ease, Flesch-Kincaid Grade, SMOG, Coleman-Liau,
Automated Readability Index, Gunning Fog and LIX, plus the raw
counts they are built from (words, sentences, syllables, characters,
polysyllabic and complex words).  Syllables use the vowel-group
heuristic with silent-e correction; for non-Latin text a
chars-per-syllable estimate is used and the scores are indicative
only, which the info struct flags via latinRatio.
"""
import math
import re

_WORD = re.compile(r"[^\W\d_]+(?:['’\-‌][^\W\d_]+)*", re.UNICODE)
_SENT_END = re.compile(r"[.!?؟…]+")
_VOWELS = re.compile(r"[aeiouy]+", re.IGNORECASE)


def _syllables(word):
    w = re.sub(r"[^A-Za-z]", "", word).lower()
    if not w:
        letters = sum(1 for c in word if c.isalpha())
        return max(1, round(letters / 3)) if letters else 1
    count = len(_VOWELS.findall(w))
    if w.endswith("e") and count > 1 and \
            not w.endswith(("le", "ee", "ye")):
        count -= 1
    return max(1, count)


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]
    multi_out = H["multi_out"]
    StructArray = H["StructArray"]

    def num(x):
        return np.array([[float(x)]])

    def readability(it, a):
        if len(a) != 1:
            raise EvalError("readability یک ورودی می‌خواهد: "
                            "[ease, grade, info] = readability(text)")
        text = H["text_of"](a[0])
        if text is None:
            raise EvalError("readability: ورودی رشتهٔ متنی است")
        if len(text) > 1_000_000:
            raise EvalError("readability: متن بیش از یک میلیون نویسه است")
        words = _WORD.findall(text)
        if not words:
            raise EvalError("readability: متن هیچ واژه‌ای ندارد")
        chunks = [c for c in _SENT_END.split(text) if _WORD.search(c)]
        sentences = max(1, len(chunks))
        W, S = len(words), sentences
        syll = [_syllables(w) for w in words]
        SY = sum(syll)
        chars = sum(len(w) for w in words)
        letters = sum(1 for c in text if c.isalpha())
        latin = sum(1 for c in text if c.isascii() and c.isalpha())
        polysyll = sum(1 for s in syll if s >= 3)
        # Gunning Fog complex words: 3+ syllables, excluding common
        # suffix-driven ones (-es, -ed) approximated by the raw count.
        complex_words = polysyll
        long_words = sum(1 for w in words if len(w) > 6)
        asl = W / S                 # average sentence length
        asw = SY / W                # average syllables per word
        flesch = 206.835 - 1.015 * asl - 84.6 * asw
        fk = 0.39 * asl + 11.8 * asw - 15.59
        smog = 1.043 * math.sqrt(polysyll * 30.0 / S) + 3.1291
        L = letters / W * 100.0
        Ss = S / W * 100.0
        coleman = 0.0588 * L - 0.296 * Ss - 15.8
        ari = 4.71 * (chars / W) + 0.5 * asl - 21.43
        fog = 0.4 * (asl + 100.0 * complex_words / W)
        lix = asl + 100.0 * long_words / W
        grade = max(0.0, fk)
        if flesch >= 90:
            level = "very easy"
        elif flesch >= 80:
            level = "easy"
        elif flesch >= 70:
            level = "fairly easy"
        elif flesch >= 60:
            level = "standard"
        elif flesch >= 50:
            level = "fairly difficult"
        elif flesch >= 30:
            level = "difficult"
        else:
            level = "very difficult"
        fields = ["fleschReadingEase", "fleschKincaidGrade", "smog",
                  "colemanLiau", "ari", "gunningFog", "lix", "level",
                  "words", "sentences", "syllables", "characters",
                  "polysyllabicWords", "longWords",
                  "avgSentenceLength", "avgSyllablesPerWord",
                  "latinRatio"]
        row = {
            "fleschReadingEase": num(flesch),
            "fleschKincaidGrade": num(fk),
            "smog": num(smog),
            "colemanLiau": num(coleman),
            "ari": num(ari),
            "gunningFog": num(fog),
            "lix": num(lix),
            "level": level,
            "words": num(W), "sentences": num(S),
            "syllables": num(SY), "characters": num(chars),
            "polysyllabicWords": num(polysyll),
            "longWords": num(long_words),
            "avgSentenceLength": num(asl),
            "avgSyllablesPerWord": num(asw),
            "latinRatio": num(latin / letters if letters else 0),
        }
        info = StructArray(fields, [[row]])
        return multi_out(it, [num(flesch), num(grade), info])

    return {"readability": (
        readability,
        "[ease, grade, info] = readability(text)\n"
        "شاخص‌های خوانایی متن در یک گذر: Flesch Reading Ease و "
        "Flesch-Kincaid Grade و SMOG و Coleman-Liau و ARI و Gunning "
        "Fog و LIX، همراه شمار خام واژه و جمله و هجا و واژه‌های "
        "چندهجایی در info و سطح کیفی ease. برای متن غیرلاتین هجا "
        "برآوردی است و latinRatio در info این را نشان می‌دهد.\n"
        "مثال: [ease, grade, info] = readability('The cat sat on "
        "the mat. The dog ran in the sun.')",
        (-1, 3), "متن و رشته")}
