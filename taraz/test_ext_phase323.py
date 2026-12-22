#!/usr/bin/env python3
"""Phase 323 tests: mcusum. Hand-traced Crosier recursion."""
import math

from mr import run_source, EvalError


def val(src, var):
    return run_source(src).env[var]


def expect_error(src):
    try:
        run_source(src)
    except EvalError:
        return
    raise AssertionError(f"expected EvalError: {src}")

# Univariate trace, mu=0, sigma=1, k=0.5, x = 0,1,1,1:
# S: 0 -> C=1, S=0.5 -> C=1.5, S=1.0 -> C=2, S=1.5.
src = "[Y, sig, info] = mcusum([0; 1; 1; 1], 0, 1, 0.5, 1.2); "
Y = val(src + "x = Y;", "x").ravel()
assert list(Y) == [0, 0.5, 1.0, 1.5]
assert float(val(src + "x = info.firstSignal;", "x")[0, 0]) == 4
sig = val(src + "x = sig;", "x").ravel()
assert list(sig) == [False, False, False, True]
# In-control noise below k never accumulates: x = 0.4 repeated,
# C each time 0.4 <= k=0.5 after reset... S stays 0.
Y2 = val("Y = mcusum([0.4; 0.4; 0.4], 0, 1, 0.5, 5); x = Y;",
         "x").ravel()
assert list(Y2) == [0, 0, 0]
# Bivariate identity: shift (1,0) each step, same trace as above;
# shift (0.6,0.8) has Mahalanobis norm 1, identical Y.
src3 = ("[Y, sig, info] = mcusum("
        "[0.6 0.8; 0.6 0.8; 0.6 0.8; 0.6 0.8], [0 0], eye(2), "
        "0.5, 1.2); ")
Y3 = val(src3 + "x = Y;", "x").ravel()
assert all(abs(y - e) < 1e-12
           for y, e in zip(Y3, [0.5, 1.0, 1.5, 2.0]))
assert float(val(src3 + "x = info.firstSignal;", "x")[0, 0]) == 3
# Correlated Sigma: x along the major axis is less surprising.
# Sigma = [[1,0.9],[0.9,1]], shift (1,1): Mahalanobis^2 =
# (1/(1-0.81)) * (1 -1.8 +1) = 0.2/0.19 = 1.0526, norm 1.026.
# One step k=0.5: Y = norm - k = 0.526.
src4 = "Y = mcusum([1 1], [0 0], [1 0.9; 0.9 1], 0.5, 5); x = Y;"
Y4 = float(val(src4, "x")[0, 0])
assert abs(Y4 - (math.sqrt(0.2 / 0.19) - 0.5)) < 1e-12
# Shift against correlation (1,-1): Mahal^2 = 3.8/0.19 = 20.
src5 = "Y = mcusum([1 -1], [0 0], [1 0.9; 0.9 1], 0.5, 5); x = Y;"
assert abs(float(val(src5, "x")[0, 0])
           - (math.sqrt(20) - 0.5)) < 1e-12
expect_error("Y = mcusum([1 2], [0 0], [1 2; 2 1], 0.5, 5);")
expect_error("Y = mcusum([1 2], [0], eye(2), 0.5, 5);")
expect_error("Y = mcusum([1 2], [0 0], eye(2), 0, 5);")
print("phase 323 mcusum: all tests passed")
