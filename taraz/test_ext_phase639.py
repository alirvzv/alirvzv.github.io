#!/usr/bin/env python3
"""Phase 639 tests: pos_tagger Universal POS rules."""
from mr import run_source, EvalError


def val(src, var):
    return run_source(src).env[var]


def tags(src):
    return val(src, "g").flat_column_major()


def expect_error(src):
    try:
        run_source(src)
    except EvalError:
        return
    raise AssertionError(f"expected EvalError: {src}")

assert tags("[t, g] = pos_tagger('The quick cat runs quickly.');") == \
    ["DET", "ADJ", "NOUN", "VERB", "ADV", "PUNCT"]
assert tags("[t, g] = pos_tagger('She is very happy');") == \
    ["PRON", "AUX", "ADV", "ADJ"]
# Suffix rules: -tion noun, -ous adjective, -ing verb, -ly adverb.
assert tags("[t, g] = pos_tagger('education is dangerous');") == \
    ["NOUN", "AUX", "ADJ"]
assert tags("[t, g, info] = pos_tagger('running slowly');") == \
    ["VERB", "ADV"]
# Capitalized mid-sentence word is a proper noun; number is NUM.
assert tags("[t, g] = pos_tagger('Ali visited Tehran in 2026');")[2] \
    == "PROPN"
assert tags("[t, g] = pos_tagger('Ali visited Tehran in 2026');")[-1] \
    == "NUM"
# Preposition and conjunction.
assert tags("[t, g] = pos_tagger('cats and dogs in homes');") == \
    ["NOUN", "CCONJ", "NOUN", "ADP", "NOUN"]
# Persian: pronoun, noun, particle را, می‌ verb.
assert tags("[t, g] = pos_tagger('من کتاب را می‌خوانم');") == \
    ["PRON", "NOUN", "PART", "VERB"]
# Persian plural ها and comparative ترین.
fa = tags("[t, g] = pos_tagger('کتاب‌ها بزرگ‌ترین هستند');")
assert fa == ["NOUN", "ADJ", "AUX"]
# info counts agree with the tag list.
src = "[t, g, info] = pos_tagger('The cat and the dog run'); "
assert float(val(src + "x = info.detCount;", "x")[0, 0]) == 2
assert float(val(src + "x = info.count;", "x")[0, 0]) == 6
expect_error("[t, g] = pos_tagger(42);")
expect_error("[t, g] = pos_tagger('   ');")
print("phase 639 pos_tagger: all tests passed")
