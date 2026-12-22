"""Phase 261: text statistics (textstats).

Word/sentence/paragraph counts, average word and sentence length,
lexical diversity, estimated reading time and the Flesch reading-ease
and Flesch-Kincaid grade formulas.  Syllables are estimated with the
standard vowel-group heuristic for Latin text; for text without Latin
vowels (e.g. Persian) a rough chars-per-syllable estimate is used, so
the readability scores are then only indicative.
"""
import re

_WORD_RE = re.compile(r"[^\W_]+(?:['’\-][^\W_]+)*", re.UNICODE)
_SENT_RE = re.compile(r"[.!?؟…]+")
_VOWEL_GROUP_RE = re.compile(r"[aeiouy]+", re.IGNORECASE)


def _syllables(word):
    w = re.sub(r"[^A-Za-z]", "", word).lower()
    if not w:
        # Non-Latin word: rough estimate, ~3 letters per syllable.
        letters = sum(1 for c in word if c.isalpha())
        return max(1, round(letters / 3)) if letters else 1
    count = len(_VOWEL_GROUP_RE.findall(w))
    if w.endswith("e") and count > 1 and not w.endswith(("le", "ee", "ye")):
        count -= 1
    return max(1, count)


def register(H):
    np = H["np"]
    EvalError = H["EvalError"]
    StructArray = H["StructArray"]

    def num(x):
        return np.array([[float(x)]])

    def textstats(it, a):
        if len(a) != 1:
            raise EvalError("textstats یک ورودی می‌خواهد: "
                            "st = textstats(text)")
        text = H["text_of"](a[0])
        if text is None:
            raise EvalError("textstats: ورودی باید رشتهٔ متنی (char یا "
                            "string) باشد")
        words = _WORD_RE.findall(text)
        n_words = len(words)
        # Sentences: chunks separated by terminal punctuation that
        # contain at least one word; text with words but no terminal
        # punctuation counts as one sentence.
        chunks = [c for c in _SENT_RE.split(text) if _WORD_RE.search(c)]
        n_sent = len(chunks) if n_words else 0
        paragraphs = [p for p in re.split(r"\n\s*\n", text.strip())
                      if p.strip()]
        n_para = len(paragraphs) if text.strip() else 0
        chars = len(text)
        chars_no_space = sum(1 for c in text if not c.isspace())
        letters = sum(1 for c in text if c.isalpha())
        syllables = sum(_syllables(w) for w in words)
        unique = len({w.lower() for w in words})
        if n_words and n_sent:
            wps = n_words / n_sent
            spw = syllables / n_words
            flesch = 206.835 - 1.015 * wps - 84.6 * spw
            grade = 0.39 * wps + 11.8 * spw - 15.59
        else:
            wps = spw = flesch = grade = 0.0
        fields = ["chars", "charsNoSpace", "letters", "words",
                  "uniqueWords", "sentences", "paragraphs", "syllables",
                  "avgWordLength", "avgSentenceLength",
                  "lexicalDiversity", "fleschReadingEase",
                  "fleschKincaidGrade", "readingTimeMin"]
        row = {
            "chars": num(chars),
            "charsNoSpace": num(chars_no_space),
            "letters": num(letters),
            "words": num(n_words),
            "uniqueWords": num(unique),
            "sentences": num(n_sent),
            "paragraphs": num(n_para),
            "syllables": num(syllables),
            "avgWordLength": num(letters / n_words if n_words else 0.0),
            "avgSentenceLength": num(wps),
            "lexicalDiversity": num(unique / n_words if n_words else 0.0),
            "fleschReadingEase": num(flesch),
            "fleschKincaidGrade": num(grade),
            # 200 words per minute, a common adult silent-reading rate.
            "readingTimeMin": num(n_words / 200.0),
        }
        return StructArray(fields, [[row]])

    help_text = (
        "st = textstats(text)\n"
        "آمار متن: شمار نویسه و واژه و جمله و بند، میانگین طول واژه و "
        "جمله، تنوع واژگانی، زمان خواندن (۲۰۰ واژه در دقیقه) و شاخص‌های "
        "خوانایی فلش و فلش-کینکید در یک ساختار. هجاها با قاعدهٔ گروه‌های "
        "واکه برآورد می‌شوند؛ برای متن فارسی شاخص خوانایی تقریبی است.\n"
        "مثال: st = textstats('The cat sat. The dog ran fast!')"
    )
    return {"textstats": (textstats, help_text, (1, 1), "متن و رشته")}
