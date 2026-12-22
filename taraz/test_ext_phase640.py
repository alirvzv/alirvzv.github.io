#!/usr/bin/env python3
"""Phase 640 tests: spellcheck Norvig correction."""
from mr import run_source, EvalError


def val(src, var):
    return run_source(src).env[var]


def expect_error(src):
    try:
        run_source(src)
    except EvalError:
        return
    raise AssertionError(f"expected EvalError: {src}")

# Transposition and deletion corrections.
src = "[r, c, info] = spellcheck('teh quik brown fox'); "
assert val(src, "c") == "the quick brown fox"
assert float(val(src + "x = info.errors;", "x")[0, 0]) == 2
assert float(val(src + "x = info.checked;", "x")[0, 0]) == 4
assert abs(float(val(src + "x = info.accuracy;", "x")[0, 0]) - 0.5) \
    < 1e-12
rows = val(src, "r").data
assert rows[0][0]["word"] == "teh"
assert rows[0][0]["suggestion"] == "the"
assert float(rows[0][0]["position"][0, 0]) == 1
# Classic misspellings resolve to the intended word.
assert val("[r, c] = spellcheck('recieve');", "c") == "receive"
assert val("[r, c] = spellcheck('adress');", "c") == "address"
assert val("[r, c] = spellcheck('seperate');", "c") == "separate"
# Correct text passes untouched, capitalization preserved.
src2 = "[r, c, info] = spellcheck('The quick brown fox'); "
assert val(src2, "c") == "The quick brown fox"
assert float(val(src2 + "x = info.errors;", "x")[0, 0]) == 0
assert val("[r, c] = spellcheck('Teh');", "c") == "The"
# Punctuation and spacing survive correction.
assert val("[r, c] = spellcheck('teh, quik!');", "c") == "the, quick!"
# Persian correction.
assert val("[r, c] = spellcheck('سلاام');", "c") == "سلام"
assert val("[r, c] = spellcheck('کتاب خوب است');", "c") == \
    "کتاب خوب است"
# User dictionary extends the vocabulary.
src3 = "[r, c, info] = spellcheck('permia is great', {'permia'}); "
assert float(val(src3 + "x = info.errors;", "x")[0, 0]) == 0
expect_error("[r, c] = spellcheck(42);")
expect_error("[r, c] = spellcheck('hello', 42);")
print("phase 640 spellcheck: all tests passed")
