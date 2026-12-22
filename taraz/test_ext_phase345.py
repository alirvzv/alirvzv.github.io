#!/usr/bin/env python3
"""Phase 345 tests: histeq / imadjust / adapthisteq / imhist."""
import numpy as np

from mr import run_source, EvalError


def val(src, var="J"):
    return run_source(src).env[var]


def expect_error(src):
    try:
        run_source(src)
    except EvalError:
        return
    raise AssertionError(f"expected EvalError: {src}")


n = 0
# histeq hand case: values {0 x4, 50 x2, 100 x2} (8 px), range
# 0..100. CDF: 0->0.5, 50->0.75, 100->1; cdf_min=0.5, mapping
# (cdf-.5)/.5*100: 0->0, 50->50, 100->100. Already spread.
J = val("J = histeq([0 0 0 0; 50 50 100 100]);")
assert np.allclose(J, [[0, 0, 0, 0], [50, 50, 100, 100]]); n += 1
# Skewed: {0 x1, 10 x6, 100 x1}: cdf 10 -> 7/8, cdf_min=1/8,
# mapped 10 -> (7/8-1/8)/(7/8)*100 = 85.714...; 0->0, 100->100.
J = val("J = histeq([0 10 10 10; 10 10 10 100]);")
assert abs(J[0, 1] - 600 / 7) < 1.0; n += 1
assert J[0, 0] == 0 and J[1, 3] == 100; n += 1
# Monotone mapping: order preserved.
J = val("J = histeq([0 20 40 60 80 100]);")
assert np.all(np.diff(J[0]) >= 0); n += 1
# Constant unchanged.
J = val("J = histeq(42*ones(3, 3));")
assert np.allclose(J, 42); n += 1
# imadjust linear stretch and saturation.
J = val("J = imadjust([0 50 100 150], [0 100], [0 255]);")
assert np.allclose(J, [[0, 127.5, 255, 255]]); n += 1
# Gamma 2 darkens midpoint: 0.5^2*255 = 63.75.
J = val("J = imadjust([0 50 100], [0 100], [0 255], 2);")
assert np.allclose(J, [[0, 63.75, 255]]); n += 1
# Inverted output range.
J = val("J = imadjust([0 100], [0 100], [255 0]);")
assert np.allclose(J, [[255, 0]]); n += 1
# Default imadjust on a ramp widens contrast (range preserved).
J = val("J = imadjust([0 25 50 75 100; 0 25 50 75 100]);")
assert J.min() == 0 and J.max() == 100; n += 1
# adapthisteq: constant unchanged; output within input range;
# local contrast of a low-contrast patch increases.
J = val("J = adapthisteq(42*ones(8, 8));")
assert np.allclose(J, 42); n += 1
img = ("[100 101 102 103 0 50 100 150; "
       "100 101 102 103 0 50 100 150; "
       "100 101 102 103 0 50 100 150; "
       "100 101 102 103 0 50 100 150]")
J = val(f"J = adapthisteq({img}, 'NumTiles', [1 2], "
        "'ClipLimit', 0.5);")
assert J.min() >= 0 and J.max() <= 150; n += 1
# Left tile values 100..103 spread wider than 3 after CLAHE.
assert J[1, 3] - J[1, 0] > 3; n += 1
# imhist counts sum to pixel count; two-value image, 2 bins.
src = "[counts, centers] = imhist([0 0 1 1], 2); "
assert val(src, "counts").ravel().tolist() == [2, 2]; n += 1
assert np.allclose(val(src, "centers").ravel(), [0.25, 0.75]); n += 1
src2 = "[counts, centers] = imhist([0 10 20 30; 40 50 60 70], 4); "
assert val(src2, "counts").sum() == 8; n += 1
assert val(src2, "counts").ravel().tolist() == [2, 2, 2, 2]; n += 1
expect_error("J = histeq(ones(3), 1);"); n += 1
expect_error("J = imadjust(ones(3), [100 0]);"); n += 1
expect_error("J = adapthisteq(ones(4), 'ClipLimit', 2);"); n += 1
print(f"phase 345 histeq/imadjust/clahe: {n} tests passed")
