#!/usr/bin/env python3
"""Phase 262 tests: levenshtein. Hand-computed expected values."""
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

assert num("[x, s] = levenshtein('kitten', 'sitting');") == 3
assert abs(num("[d, x] = levenshtein('kitten', 'sitting');")
           - (1 - 3 / 7)) < 1e-12
assert num("x = levenshtein('flaw', 'lawn');") == 2
assert num("x = levenshtein('', 'abc');") == 3
assert num("x = levenshtein('same', 'same');") == 0
assert num("[d, x] = levenshtein('', '');") == 1  # similarity of empties
assert num("x = levenshtein('Cat', 'cat');") == 1
assert num("x = levenshtein('Cat', 'cat', 'ignorecase');") == 0
# neareststr: 'aple' -> 'apple' (insert p), index 1
assert val("[x, d, i] = neareststr('aple', {'apple', 'banana', 'grape'});",
           "x") == "apple"
assert num("[b, x, i] = neareststr('aple', {'apple', 'banana'});") == 1
assert num("[b, d, x] = neareststr('bnana', {'apple', 'banana'});") == 2
# Tie: first candidate wins ('cat' is 1 from both 'bat' and 'hat').
assert val("[x, d, i] = neareststr('cat', {'bat', 'hat'});", "x") == "bat"
expect_error("x = levenshtein('a', 3);")
expect_error("[b, d] = neareststr('a', {});")
expect_error("[b, d] = neareststr('a', [1 2]);")
print("phase 262 levenshtein: all tests passed")
