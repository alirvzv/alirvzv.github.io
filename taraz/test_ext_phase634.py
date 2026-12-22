#!/usr/bin/env python3
"""Phase 634 tests: sentiment. VADER compound checked by hand."""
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


def compound(raw):
    return raw / math.sqrt(raw * raw + 15)

# 'good' has valence 1.9 in the lexicon.
assert abs(num("[s, l] = sentiment('good'); x = s;")
           - compound(1.9)) < 1e-12
assert val("[s, l] = sentiment('good');", "l") == "positive"
# Negation flips and dampens by -0.74 (VADER rule).
assert abs(num("[s, l] = sentiment('not good'); x = s;")
           - compound(1.9 * -0.74)) < 1e-12
assert val("[s, l] = sentiment('not good');", "l") == "negative"
# Intensifier 'very' scales by 1.3; exclamation adds 0.292.
assert abs(num("[s, l] = sentiment('very good'); x = s;")
           - compound(1.9 * 1.3)) < 1e-12
assert abs(num("[s, l] = sentiment('good!'); x = s;")
           - compound(1.9 + 0.292)) < 1e-12
# Ordering: excellent > good > neutral > bad > terrible.
scores = [num(f"[s, l] = sentiment('{w}'); x = s;")
          for w in ("excellent", "good", "table", "bad", "terrible")]
assert scores == sorted(scores, reverse=True)
assert scores[2] == 0
assert val("[s, l] = sentiment('the table is wooden');", "l") == \
    "neutral"
# Persian: خوب positive, negation with نیست flips it.
assert val("[s, l] = sentiment('این فیلم خوب بود');", "l") == "positive"
assert val("[s, l] = sentiment('این فیلم خوب نیست');", "l") == "negative"
assert val("[s, l] = sentiment('خدمات افتضاح بود');", "l") == "negative"
# info proportions sum to one and matched words are reported.
src = "[s, l, info] = sentiment('good bad table'); "
total = sum(num(src + f"x = info.{f};")
            for f in ("positive", "negative", "neutral"))
assert abs(total - 1) < 1e-12
assert num(src + "x = info.wordCount;") == 3
expect_error("[s, l] = sentiment(42);")
expect_error("[s, l] = sentiment('a', 'b');")
print("phase 634 sentiment: all tests passed")
