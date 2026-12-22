#!/usr/bin/env python3
"""Phase 631 tests: tokenize. Hand-derived token lists."""
from mr import run_source, EvalError


def val(src, var):
    return run_source(src).env[var]


def cell(src, var="t"):
    return val(src, var).flat_column_major()


def num(src, var="x"):
    return float(val(src, var)[0, 0])


def expect_error(src):
    try:
        run_source(src)
    except EvalError:
        return
    raise AssertionError(f"expected EvalError: {src}")

# Decimal numbers stay whole; punctuation is its own token.
assert cell("[t, info] = tokenize('قیمت 3.14 تومان است.');") == \
    ["قیمت", "3.14", "تومان", "است", "."]
src = "[t, info] = tokenize('قیمت 3.14 تومان است.'); "
assert num(src + "x = info.count;") == 5
assert num(src + "x = info.wordCount;") == 3
assert num(src + "x = info.numberCount;") == 1
assert num(src + "x = info.punctCount;") == 1
# ZWNJ compound and apostrophe compound are single tokens.
assert cell("t = tokenize('می‌شود don''t well-known');") == \
    ["می‌شود", "don't", "well-known"]
# Arabic yeh/kaf normalize to Persian.
assert cell("t = tokenize('يك كتاب');") == ["یک", "کتاب"]
# Sentence mode protects abbreviations and decimals.
assert cell("t = tokenize('Dr. Smith paid 3.14 dollars. He left!', "
            "'sentence');") == \
    ["Dr. Smith paid 3.14 dollars.", "He left!"]
assert cell("t = tokenize('سلام دنیا؟ خوبی! بله.', 'sentence');") == \
    ["سلام دنیا؟", "خوبی!", "بله."]
# Bigrams slide over word tokens only.
assert cell("t = tokenize('the cat sat down', 'ngram', 2);") == \
    ["the cat", "cat sat", "sat down"]
assert cell("t = tokenize('a b c d', 'ngram', 3);") == ["a b c", "b c d"]
# Unique count is case-insensitive.
assert num("[t, info] = tokenize('Cat cat CAT dog'); "
           "x = info.uniqueCount;") == 2
expect_error("t = tokenize(42);")
expect_error("t = tokenize('hello', 'chars');")
expect_error("t = tokenize('a b', 'ngram', 0);")
expect_error("t = tokenize('a b', 'word', 2);")
print("phase 631 tokenize: all tests passed")
