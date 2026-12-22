#!/usr/bin/env python3
"""Phase 573 tests: pivot_table. Hand-computed pivots and margins."""
import math

import numpy as np

from mr import run_source, EvalError


def val(src, var):
    return run_source(src).env[var]


def expect_error(src):
    try:
        run_source(src)
    except EvalError:
        return
    raise AssertionError(f"expected EvalError: {src}")


# a/x:[1,3] a/y:[2] b/x:[10] b/y:[] ; sums a=[4,2] b=[10,NaN]
src = ("[T, info] = pivot_table({'a';'a';'a';'b'}, {'x';'x';'y';'x'}, "
       "[1;3;2;10], 'Method', 'sum'); ")
assert list(val(src + "v = T.x;", "v").ravel()) == [4, 10]
y = val(src + "v = T.y;", "v").ravel()
assert y[0] == 2 and math.isnan(y[1])
assert np.array_equal(val(src + "v = info.counts;", "v"),
                      np.array([[2.0, 1.0], [1.0, 0.0]]))
assert float(val(src + "v = info.grand;", "v")[0, 0]) == 16

# Margins from raw data: mean margin of row a = (1+3+2)/3 = 2, not
# mean of cell means (2 and 2 -> also 2 here); use uneven counts:
# a/x:[0,0,0] mean 0, a/y:[12] mean 12, raw row mean = 3 (not 6).
src = ("[T, info] = pivot_table({'a';'a';'a';'a';'b'}, "
       "{'x';'x';'x';'y';'y'}, [0;0;0;12;8], 'Method', 'mean', "
       "'Margins', true); ")
assert list(val(src + "v = T.Total;", "v").ravel()) == [3, 8, 4]
# column margins: x mean 0, y mean (12+8)/2=10, grand 20/5=4
assert list(val(src + "v = T.x;", "v").ravel()) == [0, np.nan, 0] or \
    math.isnan(val(src + "v = T.x;", "v").ravel()[1])
assert list(val(src + "v = T.y;", "v").ravel()) == [12, 8, 10]
lab = val(src + "v = T.Row;", "v")
assert [r[0] for r in lab.data] == ["a", "b", "Total"]

# Numeric labels become C_<value> columns; count fills 0.
src = ("T = pivot_table([1;1;2], [10;20;10], [5;6;7], "
       "'Method', 'count'); ")
assert list(val(src + "v = T.C_10;", "v").ravel()) == [1, 1]
assert list(val(src + "v = T.C_20;", "v").ravel()) == [1, 0]
assert list(val(src + "v = T.Row;", "v").ravel()) == [1, 2]

# Median/std/first/last on one cell [1,2,9]: median 2, first 1, last 9.
for method, want in (("median", 2), ("first", 1), ("last", 9),
                     ("range", 8)):
    src = (f"T = pivot_table([1;1;1], [1;1;1], [1;2;9], "
           f"'Method', '{method}'); ")
    assert float(val(src + "v = T.C_1;", "v")[0, 0]) == want, method

# FillValue and dropped missing labels.
src = ("[T, info] = pivot_table({'a';'b'}, {'x';'y'}, [1;2], "
       "'FillValue', -1); ")
assert list(val(src + "v = T.y;", "v").ravel()) == [-1, 2]
src = ("[T, info] = pivot_table([1;NaN;2], [1;1;1], [5;99;7], "
       "'Method', 'sum'); ")
assert float(val(src + "v = info.droppedMissing;", "v")[0, 0]) == 1
assert float(val(src + "v = info.grand;", "v")[0, 0]) == 12

expect_error("T = pivot_table({'a'}, {'x';'y'}, [1]);")
expect_error("T = pivot_table({'a'}, {'x'}, [1], 'Method', 'bogus');")
print("phase 573 pivot_table: all tests passed")
