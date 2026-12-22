#!/usr/bin/env python3
"""Phase 342 tests: imgaussfilt / medfilt2 / imsharpen."""
import math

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
# Constant preserved exactly, any padding.
for pad in ("replicate", "symmetric", "circular"):
    J = val(f"J = imgaussfilt(7*ones(5, 5), 1.5, 'Padding', '{pad}');")
    assert np.allclose(J, 7); n += 1
# Impulse response centre: sigma=1, size=5 kernel
# k = exp(-x^2/2)/sum, x=-2..2; centre weight k0^2 * 100.
x = np.arange(-2, 3, dtype=float)
k = np.exp(-x ** 2 / 2); k /= k.sum()
J = val("J = imgaussfilt([0 0 0 0 0; 0 0 0 0 0; 0 0 100 0 0; "
        "0 0 0 0 0; 0 0 0 0 0], 1);")
assert abs(J[2, 2] - 100 * k[2] ** 2) < 1e-10; n += 1
assert abs(J[2, 3] - 100 * k[2] * k[3]) < 1e-10; n += 1
assert abs(J.sum() - 100) < 1e-9; n += 1   # mass preserved (interior)
# Anisotropic sigma: blur only along columns with [tiny, 1] approx:
# sigma row 0.01 -> kernel ~delta.
J = val("J = imgaussfilt([0 0 100 0 0], [0.01 1]);")
assert J.shape == (1, 5) and abs(J[0, 2] - 100 * k[2]) < 0.01; n += 1
# medfilt2 removes impulse, keeps constant.
J = val("J = medfilt2([1 1 1; 1 99 1; 1 1 1], [3 3], 'replicate');")
assert np.allclose(J, 1); n += 1
# Median of 1..9 window = 5 at centre.
J = val("J = medfilt2([1 2 3; 4 5 6; 7 8 9], [3 3], 'replicate');")
assert J[1, 1] == 5; n += 1
# Step edge preserved by median: left half 0 right half 100,
# 3x3 symmetric: columns stay 0,0,100,100 in middle row.
J = val("J = medfilt2([0 0 100 100; 0 0 100 100; 0 0 100 100], "
        "[3 3], 'symmetric');")
assert J[1].tolist() == [0, 0, 100, 100]; n += 1
# Zero padding (default) darkens corners of constant image:
# corner window has five 0s and four 10s -> median 0.
J = val("J = medfilt2(10*ones(3, 3));")
assert J[0, 0] == 0 and J[1, 1] == 10; n += 1
# imsharpen: constant unchanged; Amount 0 = identity.
J = val("J = imsharpen(50*ones(4, 4), 'Amount', 2);")
assert np.allclose(J, 50); n += 1
J = val("J = imsharpen([0 10; 20 30], 'Amount', 0);")
assert np.allclose(J, [[0, 10], [20, 30]]); n += 1
# Step edge: sharpening overshoots on both sides.
J = val("J = imsharpen([0 0 100 100; 0 0 100 100; 0 0 100 100], "
        "'Radius', 1, 'Amount', 1);")
assert J[1, 1] < 0 and J[1, 2] > 100; n += 1
# Threshold above the detail suppresses sharpening entirely.
J = val("J = imsharpen([0 0 100 100; 0 0 100 100], 'Amount', 1, "
        "'Threshold', 1000);")
assert np.allclose(J, [[0, 0, 100, 100]] * 2); n += 1
expect_error("J = imgaussfilt(ones(3), -1);"); n += 1
expect_error("J = imgaussfilt(ones(3), 1, 'FilterSize', 4);"); n += 1
expect_error("J = medfilt2(ones(3), [2 2]);"); n += 1
expect_error("J = imsharpen(ones(3), 'Radius', 0);"); n += 1
print(f"phase 342 imgaussfilt/medfilt2/imsharpen: {n} tests passed")
