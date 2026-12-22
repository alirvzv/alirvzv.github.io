#!/usr/bin/env python3
"""Phase 614 tests: parallelcoords. Hand-computed expected values."""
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

# Perfectly anti-correlated axes: min-max scaled rows are
# [0 1], [0.5 0.5], [1 0]; adjacent correlation -1; the outer
# polylines have length sqrt(1+1)=sqrt(2), the middle one too.
src = "[scaled, info] = parallelcoords([1 10; 2 8; 3 6]); "
assert list(val(src + "x = scaled(1, :);", "x")[0]) == [0, 1]
assert list(val(src + "x = scaled(2, :);", "x")[0]) == [0.5, 0.5]
assert list(val(src + "x = scaled(3, :);", "x")[0]) == [1, 0]
assert abs(num(src + "x = info.adjacentCorr(1);") + 1) < 1e-12
assert abs(num(src + "x = info.lineLengths(1);") - math.sqrt(2)) < 1e-12
assert list(val(src + "x = info.axisMin;", "x")[0]) == [1, 6]
assert list(val(src + "x = info.axisMax;", "x")[0]) == [3, 10]
# z-score columns have zero mean; robust centre is the median.
src = "[scaled, info] = parallelcoords([1 10; 2 8; 3 6], " \
      "'Normalize', 'zscore'); "
assert abs(num(src + "x = mean(scaled(:, 1));")) < 1e-12
src = "[scaled, info] = parallelcoords([1 10; 2 8; 100 6], " \
      "'Normalize', 'robust'); "
assert num(src + "x = info.centre(1);") == 2
# Group means of scaled data.
src = ("[scaled, info] = parallelcoords([0 0; 2 2; 4 4; 6 6], "
       "'Group', [1;1;2;2]); ")
assert abs(num(src + "x = info.groupMeans(1, 1);") - 1 / 6) < 1e-12
assert abs(num(src + "x = info.groupMeans(2, 1);") - 5 / 6) < 1e-12
# Suggested order never scores below the given order.
src = "[scaled, info] = parallelcoords([1 5 2; 2 4 9; 3 3 4; 4 2 7]); "
assert num(src + "x = info.orderScore;") >= \
    num(src + "x = info.baseScore;") - 1e-12
assert sorted(val(src + "x = info.suggestedOrder;", "x")[0]) == [1, 2, 3]
expect_error("[s, i] = parallelcoords([1; 2; 3]);")
expect_error("[s, i] = parallelcoords([1 2; 3 4], 'Normalize', 'log');")
print("phase 614 parallelcoords: all tests passed")
