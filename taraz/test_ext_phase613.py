#!/usr/bin/env python3
"""Phase 613 tests: treemap. Hand-computed expected values."""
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

# Four equal values: four squares of area 0.25, aspect 1, share 0.25.
src = "[rects, info] = treemap([1 1 1 1]); "
assert abs(num(src + "x = info.leafAreaSum;") - 1) < 1e-12
assert abs(num(src + "x = info.worstAspect;") - 1) < 1e-9
assert abs(num(src + "x = rects(1, 5);") - 0.25) < 1e-12
areas = val(src + "x = (rects(:, 9) .* rects(:, 10))';", "x")[0]
assert all(abs(v - 0.25) < 1e-12 for v in areas)
# Areas are exactly proportional to values on any canvas.
src = "[rects, info] = treemap([6 6 4 3 2 2 1], 'Canvas', [2 1]); "
assert abs(num(src + "x = info.leafAreaSum;") - 2) < 1e-12
ratio = num(src + "x = (rects(1,9)*rects(1,10)) / "
                  "(rects(7,9)*rects(7,10));")
assert abs(ratio - 6) < 1e-9
# Squarified beats slice-and-dice on a skewed distribution.
skew = "[100 1 1 1 1 1 1 1]"
sq = num(f"[r, info] = treemap({skew}); x = info.worstAspect;")
sl = num(f"[r, info] = treemap({skew}, 'Algorithm', 'slice'); "
         "x = info.worstAspect;")
assert sq < sl
# Hierarchy: node1 (root child) holds node2 (leaves 3,1) and leaf 5
# (value 2): effective values 6 and 4, node2 share 4/6, and leaf
# rectangles sit inside their parents.
src = ("[rects, info] = treemap([0 0 3 1 2], "
       "'Parent', [0 1 2 2 1]); ")
assert num(src + "x = rects(1, 4);") == 6
assert num(src + "x = rects(2, 4);") == 4
assert abs(num(src + "x = rects(2, 5);") - 4 / 6) < 1e-12
assert num(src + "x = info.maxDepth;") == 2
inside = num(src + "x = rects(3,7) >= rects(2,7) - 1e-12 && "
                   "rects(3,7)+rects(3,9) <= rects(2,7)+rects(2,9) "
                   "+ 1e-12;")
assert inside == 1
assert abs(num(src + "x = info.leafAreaSum;") - 1) < 1e-12
expect_error("[r, i] = treemap([1 -1]);")
expect_error("[r, i] = treemap([1 1], 'Parent', [2 1]);")
expect_error("[r, i] = treemap([0 0]);")
print("phase 613 treemap: all tests passed")
