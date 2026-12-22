#!/usr/bin/env python3
"""Phase 603 tests: boxplot. Hand-computed expected values."""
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

# 1:10 type-7 quartiles: q1 3.25, median 5.5, q3 7.75, IQR 4.5,
# whiskers reach 1 and 10, no outliers, notch half-width 1.58*4.5/sqrt(10).
src = "[stats, info] = boxplot((1:10)'); "
row = val(src + "x = stats;", "x")[0]
assert row[1] == 10 and row[2] == 1 and row[6] == 10
assert abs(row[3] - 3.25) < 1e-12 and abs(row[4] - 5.5) < 1e-12
assert abs(row[5] - 7.75) < 1e-12 and abs(row[9] - 4.5) < 1e-12
assert row[7] == 1 and row[8] == 10 and row[14] == 0
assert abs(row[12] - (5.5 - 1.58 * 4.5 / math.sqrt(10))) < 1e-12
assert abs(row[10] - 5.5) < 1e-12
# [1:10 100]: q1 3.5, median 6, q3 8.5, IQR 5, upper fence 16,
# so 100 is the sole outlier and the upper whisker stops at 10.
src = "[stats, info] = boxplot([1:10 100]'); "
row = val(src + "x = stats;", "x")[0]
assert abs(row[3] - 3.5) < 1e-12 and abs(row[4] - 6) < 1e-12
assert abs(row[5] - 8.5) < 1e-12 and row[8] == 10 and row[14] == 1
assert num(src + "x = info.totalOutliers;") == 1
assert num(src + "o = info.outliers{1}; x = o(1);") == 100
# Two columns are two groups; Group option splits one vector.
src = "[stats, info] = boxplot([1 10; 2 20; 3 30]); "
assert num(src + "x = stats(1, 5);") == 2
assert num(src + "x = stats(2, 5);") == 20
src = ("[stats, info] = boxplot([1;2;3;10;20;30], "
       "'Group', [1;1;1;2;2;2]); ")
assert num(src + "x = stats(2, 5);") == 20
assert num(src + "x = info.overallMedian;") == 6.5
expect_error("[s, i] = boxplot([1;2;3], 'Whisker', -1);")
expect_error("[s, i] = boxplot([1;2;3], 'Group', [1;2]);")
print("phase 603 boxplot: all tests passed")
