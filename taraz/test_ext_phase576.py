#!/usr/bin/env python3
"""Phase 576 tests: fillmissing. Hand-computed fills."""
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


# Linear between 1,3,5 -> 2,4; orientation preserved (row).
src = "[y, info] = fillmissing([1 NaN 3 NaN 5], 'linear'); "
assert list(val(src + "x = y;", "x").ravel()) == [1, 2, 3, 4, 5]
assert float(val(src + "x = info.filled;", "x")[0, 0]) == 2
assert float(val(src + "x = info.remaining;", "x")[0, 0]) == 0

# SamplePoints: x=0->0, x=3->9, gap at x=1 -> 3.
src = ("y = fillmissing([0;NaN;9], 'linear', 'SamplePoints', "
       "[0;1;3]); ")
assert list(val(src + "x = y;", "x").ravel()) == [0, 3, 9]

# previous/next/nearest/constant.
cases = [("'previous'", [1, 1, 3]), ("'next'", [1, 3, 3]),
         ("'nearest'", [1, 1, 3]), ("'constant', -7", [1, -7, 3])]
for args, want in cases:
    src = f"y = fillmissing([1 NaN 3], {args}); "
    assert list(val(src + "x = y;", "x").ravel()) == want, args

# EndValues: linear leaves ends by default; nearest/extrap/number fill.
src = "y = fillmissing([NaN 2 4 NaN], 'linear'); "
y = val(src + "x = y;", "x").ravel()
assert math.isnan(y[0]) and math.isnan(y[3])
src = ("y = fillmissing([NaN 2 4 NaN], 'linear', 'EndValues', "
       "'nearest'); ")
assert list(val(src + "x = y;", "x").ravel()) == [2, 2, 4, 4]
# extrap: slope 2 per step -> 0 and 6.
src = ("y = fillmissing([NaN 2 4 NaN], 'linear', 'EndValues', "
       "'extrap'); ")
assert list(val(src + "x = y;", "x").ravel()) == [0, 2, 4, 6]
src = "y = fillmissing([NaN 2 4], 'linear', 'EndValues', 99); "
assert list(val(src + "x = y;", "x").ravel()) == [99, 2, 4]

# MaxGap 1: single gap filled, double gap left.
src = ("[y, info] = fillmissing([0 NaN 2 NaN NaN 5], 'linear', "
       "'MaxGap', 1); ")
y = val(src + "x = y;", "x").ravel()
assert y[1] == 1 and math.isnan(y[3]) and math.isnan(y[4])
assert float(val(src + "x = info.remaining;", "x")[0, 0]) == 2

# Spline through (0,0),(1,1),(2,0) natural: at x=0.5 value 0.6875?
# m = [0,-3,0]; segment0 a=b=0.5: 0.5*0+0.5*1 + ((0.125-0.5)*0 +
# (0.125-0.5)*(-3))/6 = 0.5 + 1.125/6 = 0.6875. SamplePoints 0,.5,1,2
# with NaN at .5.
src = ("y = fillmissing([0;NaN;1;0], 'spline', 'SamplePoints', "
       "[0;0.5;1;2]); ")
assert abs(val(src + "x = y;", "x").ravel()[1] - 0.6875) < 1e-12

# pchip monotone data stays within segment bounds: (0,0),(1,1),(2,1)
# gap at 0.5 between 0 and 1.
src = ("y = fillmissing([0;NaN;1;1], 'pchip', 'SamplePoints', "
       "[0;0.5;1;2]); ")
v = val(src + "x = y;", "x").ravel()[1]
assert 0 < v < 1

# movmean window 3 at center of [1,NaN,3] -> mean(1,3)=2;
# movmedian of [1,NaN,3,100] window 3 at idx2 -> median(1,3)=2.
src = "y = fillmissing([1 NaN 3], 'movmean', 3); "
assert list(val(src + "x = y;", "x").ravel()) == [1, 2, 3]
src = "y = fillmissing([1;NaN;3;100], 'movmedian', 3); "
assert list(val(src + "x = y;", "x").ravel()) == [1, 2, 3, 100]

# Matrix columnwise.
src = "y = fillmissing([1 NaN; NaN 4; 3 6], 'linear', 'EndValues', 'nearest'); "
assert np.array_equal(val(src + "x = y;", "x"),
                      np.array([[1, 4], [2, 4], [3, 6]], dtype=float))

expect_error("y = fillmissing([1 NaN], 'cubic');")
expect_error("y = fillmissing([1 NaN 3], 'linear', 'SamplePoints', [0;0;1]);")
expect_error("y = fillmissing([1 NaN], 'linear', 'MaxGap', -1);")
print("phase 576 fillmissing: all tests passed")
