#!/usr/bin/env python3
"""Phase 606 tests: contourdata. Hand-computed expected values."""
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

# Plane z = x + y, level 1.5: the iso-line runs (0,1.5)-(1.5,0),
# length 1.5*sqrt(2); every segment endpoint satisfies x+y=1.5.
src = ("[s, info] = contourdata(0:2, 0:2, [0 1 2; 1 2 3; 2 3 4], 1.5); ")
assert abs(num(src + "x = info.perLevel(1, 5);")
           - 1.5 * math.sqrt(2)) < 1e-9
assert num(src + "x = info.perLevel(1, 4);") == 0
dev = num(src + "x = max(max(abs([s(:,1)+s(:,2)-1.5, "
                "s(:,3)+s(:,4)-1.5])));")
assert dev < 1e-9
# Unit circle z = x^2+y^2 at level 1: one closed loop, length ~2*pi,
# enclosed area ~pi (marching squares on a 0.05 grid).
src = ("[s, info] = contourdata(-2:0.05:2, -2:0.05:2, "
       "meshgrid(-2:0.05:2).^2 + meshgrid(-2:0.05:2)'.^2, 1); ")
assert num(src + "x = info.perLevel(1, 4);") == 1
assert abs(num(src + "x = info.perLevel(1, 5);") - 2 * math.pi) < 0.05
assert abs(num(src + "x = info.perLevel(1, 6);") - math.pi) < 0.05
# A level outside the range yields no segments, not an error.
src = "[s, info] = contourdata(0:2, 0:2, [0 1 2; 1 2 3; 2 3 4], 99); "
assert num(src + "x = size(s, 1);") == 0
assert num(src + "x = info.totalSegments;") == 0
# Two levels are reported separately, in ascending order.
src = ("[s, info] = contourdata(0:2, 0:2, [0 1 2; 1 2 3; 2 3 4], "
       "[2.5 0.5]); ")
assert list(val(src + "x = info.levels;", "x")[0]) == [0.5, 2.5]
assert abs(num(src + "x = info.perLevel(1, 5);")
           - 0.5 * math.sqrt(2)) < 1e-9
expect_error("[s, i] = contourdata(0:2, 0:3, [0 1 2; 1 2 3; 2 3 4], 1);")
expect_error("[s, i] = contourdata([0 2 1], 0:2, [0 1 2; 1 2 3; 2 3 4], 1);")
print("phase 606 contourdata: all tests passed")
