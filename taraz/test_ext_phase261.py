#!/usr/bin/env python3
"""Phase 261 tests: textstats. Hand-computed expected values."""
import math

from mr import run_source, EvalError


def val(src, var):
    return run_source(src).env[var]


def num(src, var="x"):
    return float(val(src, var)[0, 0])


def expect_error(src):
    try:
        run_source(src)
    except EvalError:
        return
    raise AssertionError(f"expected EvalError: {src}")

# "The cat sat. The dog ran fast!": 7 words, 2 sentences, 6 unique,
# 22 letters, 7 syllables (every word monosyllabic).
src = "st = textstats('The cat sat. The dog ran fast!'); "
assert num(src + "x = st.words;") == 7
assert num(src + "x = st.sentences;") == 2
assert num(src + "x = st.uniqueWords;") == 6
assert num(src + "x = st.letters;") == 22
assert num(src + "x = st.chars;") == 30
assert num(src + "x = st.syllables;") == 7
assert abs(num(src + "x = st.avgSentenceLength;") - 3.5) < 1e-12
assert abs(num(src + "x = st.lexicalDiversity;") - 6 / 7) < 1e-12
# Flesch: 206.835 - 1.015*3.5 - 84.6*1 = 118.6825
assert abs(num(src + "x = st.fleschReadingEase;") - 118.6825) < 1e-9
# FK grade: 0.39*3.5 + 11.8*1 - 15.59 = -2.425
assert abs(num(src + "x = st.fleschKincaidGrade;") - (-2.425)) < 1e-9
assert abs(num(src + "x = st.readingTimeMin;") - 7 / 200) < 1e-12
# No terminal punctuation still counts as one sentence; two paragraphs.
src2 = "st = textstats(sprintf('one two three\\n\\nfour five')); "
assert num(src2 + "x = st.words;") == 5
assert num(src2 + "x = st.sentences;") == 1
assert num(src2 + "x = st.paragraphs;") == 2
# Empty text: all-zero statistics, no error.
assert num("st = textstats(''); x = st.words;") == 0
assert num("st = textstats(''); x = st.fleschReadingEase;") == 0
expect_error("st = textstats(42);")
expect_error("st = textstats('a', 'b');")
print("phase 261 textstats: all tests passed")
