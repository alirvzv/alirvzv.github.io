#!/usr/bin/env python3
"""Phase 611 tests: ternaryplot. Hand-computed expected values."""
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

# Pure components land on the vertices: a (0.5, sqrt3/2), b (0,0), c (1,0).
src = "[data, info] = ternaryplot([1 0 0; 0 1 0; 0 0 1]); "
assert abs(num(src + "x = data(1, 4);") - 0.5) < 1e-12
assert abs(num(src + "x = data(1, 5);") - math.sqrt(3) / 2) < 1e-12
assert num(src + "x = data(2, 4);") == 0
assert num(src + "x = data(2, 5);") == 0
assert num(src + "x = data(3, 4);") == 1
# Equal composition: centroid of the triangle, clr all zero,
# Aitchison distance to a centre of itself is zero.
src = "[data, info] = ternaryplot([1 1 1]); "
assert abs(num(src + "x = data(1, 4);") - 0.5) < 1e-12
assert abs(num(src + "x = data(1, 5);") - math.sqrt(3) / 6) < 1e-12
assert num(src + "x = max(abs(data(1, 6:8)));") < 1e-12
assert num(src + "x = data(1, 9);") < 1e-12
# Closure: [2 3 5] closes to [0.2 0.3 0.5], x = 0.5 + 0.1 = 0.6.
src = "[data, info] = ternaryplot([2 3 5]); "
assert abs(num(src + "x = data(1, 1);") - 0.2) < 1e-12
assert abs(num(src + "x = data(1, 4);") - 0.6) < 1e-12
# Symmetric design: compositional centre is [1/3 1/3 1/3] and all
# three Aitchison distances are equal.
src = "[data, info] = ternaryplot([3 1 1; 1 3 1; 1 1 3]); "
assert abs(num(src + "x = info.centre(1);") - 1 / 3) < 1e-12
d = val(src + "x = data(:, 9)';", "x")[0]
assert max(d) - min(d) < 1e-12 and d[0] > 0
# Gridlines: 9 shares x 3 components at the default 0.1 step.
assert num(src + "x = numel(info.gridlines);") == 27
# clr rows always sum to zero.
src = "[data, info] = ternaryplot([5 2 1; 1 4 3]); "
assert num(src + "x = max(abs(sum(data(:, 6:8), 2)));") < 1e-12
expect_error("[d, i] = ternaryplot([1 -1 2]);")
expect_error("[d, i] = ternaryplot([1 2; 3 4]);")
expect_error("[d, i] = ternaryplot([0 0 0]);")
print("phase 611 ternaryplot: all tests passed")
