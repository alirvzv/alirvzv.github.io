#!/usr/bin/env python3
"""Phase 642 tests: languagedetect script + trigram profiles."""
from mr import run_source, EvalError


def val(src, var):
    return run_source(src).env[var]


def lang(text):
    return val(f"[l, c, info] = languagedetect('{text}');", "l")


def expect_error(src):
    try:
        run_source(src)
    except EvalError:
        return
    raise AssertionError(f"expected EvalError: {src}")

assert lang("the cat is on the table and the dog is in the garden "
            "with the children") == "en"
assert lang("der hund ist im garten und die katze ist im haus mit "
            "den kindern") == "de"
assert lang("le chat est dans la maison et le chien est dans le "
            "jardin avec les enfants") == "fr"
assert lang("el gato está en la casa y el perro está en el jardín "
            "con los niños") == "es"
assert lang("il gatto è nella casa e il cane è nel giardino con i "
            "bambini") == "it"
assert lang("o gato está na casa e o cachorro está no jardim com "
            "as crianças") == "pt"
assert lang("de kat is in het huis en de hond is in de tuin met "
            "de kinderen") == "nl"
assert lang("kedi evde ve köpek bahçede çocuklarla birlikte "
            "oynuyor") == "tr"
# Script-settled languages.
assert lang("این یک متن فارسی برای تشخیص زبان است و در آن واژه‌های "
            "بسیاری هست") == "fa"
assert lang("هذا نص عربي لاكتشاف اللغة وفيه كلمات كثيرة") == "ar"
assert lang("это русский текст для определения языка и в нём много "
            "слов") == "ru"
assert lang("これは日本語のテキストです") == "ja"
assert lang("이것은 한국어 텍스트입니다") == "ko"
assert lang("这是一个中文文本用于语言检测") == "zh"
# Confidence in (0, 1]; candidates ranked with the winner first.
src = "[l, c, info] = languagedetect('the quick brown fox jumps " \
      "over the lazy dog and runs to the river'); "
conf = float(val(src, "c")[0, 0])
assert 0 < conf <= 1
cands = val(src + "x = info.candidates;", "x").flat_column_major()
assert cands[0] == "en" and len(cands) == 8
expect_error("[l, c] = languagedetect('ab');")
expect_error("[l, c] = languagedetect(42);")
print("phase 642 languagedetect: all tests passed")
