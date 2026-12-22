#!/usr/bin/env python3
"""Phase 578 tests: normalize. Hand-computed scalings."""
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


# zscore [1,2,3]: mean 2 std 1 -> [-1,0,1].
src = "[y, info] = normalize([1;2;3], 'zscore'); "
assert list(val(src + "x = y;", "x").ravel()) == [-1, 0, 1]
assert float(val(src + "x = info.center;", "x")[0, 0]) == 2
assert float(val(src + "x = info.scale;", "x")[0, 0]) == 1

# Default method zscore; row vector normalized along itself.
src = "y = normalize([10 20 30]); "
assert list(val(src + "x = y;", "x").ravel()) == [-1, 0, 1]

# range to [0,1] and [-1,1]: [2,4,6] -> [0,.5,1], [-1,0,1].
src = "y = normalize([2;4;6], 'range'); "
assert list(val(src + "x = y;", "x").ravel()) == [0, 0.5, 1]
src = "y = normalize([2;4;6], 'range', 'Range', [-1 1]); "
assert list(val(src + "x = y;", "x").ravel()) == [-1, 0, 1]

# maxabs, l2, l1 on [3;-4]: maxabs [0.75;-1], l2 [0.6;-0.8],
# l1 [3/7;-4/7].
for method, want in (("maxabs", [0.75, -1]), ("norm", [0.6, -0.8]),
                     ("l1", [3 / 7, -4 / 7])):
    src = f"y = normalize([3;-4], '{method}'); "
    assert np.allclose(val(src + "x = y;", "x").ravel(), want), method

# robust [1,2,3,4,100]: median 3, MAD=1*1.4826 -> center element 0,
# first (1-3)/1.4826.
src = "[y, info] = normalize([1;2;3;4;100], 'robust'); "
y = val(src + "x = y;", "x").ravel()
assert y[2] == 0 and abs(y[0] - (-2 / 1.4826)) < 1e-12
assert float(val(src + "x = info.center;", "x")[0, 0]) == 3

# center/scale, iqr: [1,2,3,4] median 2.5 IQR 1.5 -> first -1.
src = "y = normalize([1;2;3;4], 'iqr'); "
assert abs(val(src + "x = y;", "x").ravel()[0] - (-1)) < 1e-12
src = "y = normalize([1;2;3], 'center'); "
assert list(val(src + "x = y;", "x").ravel()) == [-1, 0, 1]

# softmax sums to 1; equal inputs -> equal outputs.
src = "y = normalize([1;1;1], 'softmax'); "
assert np.allclose(val(src + "x = y;", "x").ravel(), [1 / 3] * 3)

# Dim 2 row-wise; NaN omitted and preserved; constant -> zeros.
src = "y = normalize([1 2 3; 10 20 30], 'zscore', 'Dim', 2); "
assert np.allclose(val(src + "x = y;", "x"),
                   [[-1, 0, 1], [-1, 0, 1]])
src = "y = normalize([1;NaN;3], 'zscore'); "
y = val(src + "x = y;", "x").ravel()
# mean 2, std sqrt(2): (1-2)/sqrt2, NaN, (3-2)/sqrt2
assert abs(y[0] + 1 / math.sqrt(2)) < 1e-12 and math.isnan(y[1])
src = "y = normalize([5;5;5], 'zscore'); "
assert list(val(src + "x = y;", "x").ravel()) == [0, 0, 0]

# Columnwise default on matrix.
src = "[y, info] = normalize([1 10; 2 20; 3 30], 'zscore'); "
assert np.allclose(val(src + "x = y;", "x"),
                   [[-1, -1], [0, 0], [1, 1]])
assert list(val(src + "x = info.center;", "x").ravel()) == [2, 20]

expect_error("y = normalize([1;2], 'bogus');")
expect_error("y = normalize([1;2], 'range', 'Range', [1 0]);")
expect_error("y = normalize([1;2], 'zscore', 'Dim', 3);")
print("phase 578 normalize: all tests passed")
