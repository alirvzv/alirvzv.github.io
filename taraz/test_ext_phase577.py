#!/usr/bin/env python3
"""Phase 577 tests: rmmissing. Hand-computed removals."""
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


# Matrix rows with any NaN removed; mask reports them.
src = "[y, removed, info] = rmmissing([1 2; NaN 4; 5 6]); "
assert np.array_equal(val(src + "x = y;", "x"),
                      np.array([[1, 2], [5, 6]], dtype=float))
assert list(val(src + "x = removed;", "x").ravel()) == [False, True,
                                                        False]
assert float(val(src + "x = info.removedCount;", "x")[0, 0]) == 1

# MinNumMissing 2 keeps row with a single NaN.
src = "y = rmmissing([1 NaN; NaN NaN; 5 6], 'MinNumMissing', 2); "
assert val(src + "x = y;", "x").shape == (2, 2)

# Row vector elements.
src = "[y, removed] = rmmissing([1 NaN 3 NaN 5]); "
assert list(val(src + "x = y;", "x").ravel()) == [1, 3, 5]
assert val(src + "x = y;", "x").shape == (1, 3)

# Dimension 2 removes columns with NaN.
src = "y = rmmissing([1 NaN 3; 4 5 6], 'Dimension', 2); "
assert np.array_equal(val(src + "x = y;", "x"),
                      np.array([[1, 3], [4, 6]], dtype=float))

# Outliers: [1..5, 100] median 3.5, MAD*1.4826 = 1.5*1.4826=2.2239,
# 3*MAD=6.67 -> only 100 out (deviation 96.5); quartiles q1=2.25
# q3=4.75 IQR=2.5, fence 4.75+3.75=8.5 -> only 100; mean/std:
# mean 115/6=19.17 std~38.9, 3sd huge -> none out. Use factor 1:
# |100-19.17|=80.8 > 38.9 out; |1-19.17|=18.2 in.
src = "[y, removed] = rmmissing([1;2;3;4;5;100], 'OutlierMethod', 'median'); "
assert list(val(src + "x = y;", "x").ravel()) == [1, 2, 3, 4, 5]
src = "[y, removed] = rmmissing([1;2;3;4;5;100], 'OutlierMethod', 'quartiles'); "
assert list(val(src + "x = y;", "x").ravel()) == [1, 2, 3, 4, 5]
src = ("[y, removed] = rmmissing([1;2;3;4;5;100], 'OutlierMethod', "
       "'mean', 'ThresholdFactor', 1); ")
assert list(val(src + "x = y;", "x").ravel()) == [1, 2, 3, 4, 5]

# Missing + outlier together.
src = ("[y, removed, info] = rmmissing([1;2;3;4;5;NaN;100], "
       "'OutlierMethod', 'median'); ")
assert list(val(src + "x = y;", "x").ravel()) == [1, 2, 3, 4, 5]
assert float(val(src + "x = info.removedCount;", "x")[0, 0]) == 2

# Table keeps type/names; string column missing counts.
src = ("T = table([1;2;3], [\"a\"; strings(1,1); \"c\"], "
       "'VariableNames', {'v','g'}); [y, removed] = rmmissing(T); ")
assert list(val(src + "x = y.v;", "x").ravel()) == [1, 3]
assert float(val(src + "x = istable(y);", "x")[0, 0]) == 1

# String array rows.
src = "[y, removed] = rmmissing([\"a\"; strings(1,1); \"c\"]); "
y = val(src + "x = y;", "x")
assert [r[0] for r in y.data] == ["a", "c"]

expect_error("y = rmmissing([1;2], 'OutlierMethod', 'bogus');")
expect_error("y = rmmissing([1;2], 'MinNumMissing', 0);")
expect_error("y = rmmissing([1;2], 'Dimension', 3);")
print("phase 577 rmmissing: all tests passed")
