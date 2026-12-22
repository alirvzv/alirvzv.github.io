#!/usr/bin/env python3
"""Phase 699 tests: recommender. Hand-reasoned CF predictions."""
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

# Users 1 and 2 agree (5,4); user 2 rated item 3 as 1, user 3 is the
# opposite taste.  Hand-computed prediction for (1,3) is about 2.17.
src = ("R = [5 4 0; 5 4 1; 1 2 5]; [pred, info] = recommender(R); ")
p13 = num(src + "x = pred(1,3);")
assert p13 < 2.5, p13
# Observed entries are preserved exactly.
assert num(src + "x = pred(3,3);") == 5
assert num(src + "x = pred(1,1);") == 5
# Top item for user 1 is the only unrated one: item 3.
assert num(src + "x = info.topItems(1,1);") == 3
# Similarity: user1~user2 positive, user1~user3 negative.
assert num(src + "x = info.similarity(1,2);") > 0
assert num(src + "x = info.similarity(1,3);") < 0
# Item-based: items 1 and 2 move together; (3,3) observed, and the
# missing (1,3) again predicts low.
src2 = ("R = [5 4 0; 5 4 1; 1 2 5]; [pred, info] = "
        "recommender(R, 'Method', 'item'); ")
assert num(src2 + "x = pred(1,3);") < 3
# A user with no ratings falls back to item means: item1 mean = 5.
src3 = "R = [5 1; 5 1; 0 0]; [pred, info] = recommender(R); "
assert abs(num(src3 + "x = pred(3,1);") - 5) < 1e-9
assert abs(num(src3 + "x = pred(3,2);") - 1) < 1e-9
expect_error("recommender(zeros(3,3));")
expect_error("recommender([1 2; 3 4], 'Method', 'svd');")
print("phase 699 recommender: all tests passed")
