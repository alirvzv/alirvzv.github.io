#!/usr/bin/env python3
"""Phase 309 tests: c2d, d2c. Closed-form references."""
import math

import numpy as np

from mr import run_source, EvalError


def val(src, var="x"):
    return run_source(src).env[var]


def num(src, var="x"):
    return float(val(src, var)[0, 0])


def expect_error(src):
    try:
        run_source(src)
    except EvalError:
        return
    raise AssertionError(f"expected EvalError: {src}")

# ZOH of 1/(s+1), Ts=1: (1-e^-1)/(z-e^-1) as polynomial pair
# [0, 1-e^-1]/[1, -e^-1]; DC gain preserved = 1.
src = "sysd = c2d(tf(1, [1 1]), 1); "
b = val(src + "x = sysd.Numerator;").ravel()
a = val(src + "x = sysd.Denominator;").ravel()
assert np.allclose(a, [1, -math.exp(-1)], atol=1e-12)
assert abs(np.sum(b) / np.sum(a) - 1) < 1e-12
assert abs(b[-1] - (1 - math.exp(-1))) < 1e-12
assert num(src + "x = sysd.Ts;") == 1
# Tustin of 1/(s+1), Ts=1: s -> 2(z-1)/(z+1):
# (z+1)/(2z-2+z+1) = (z+1)/(3z-1) -> b=[1/3 1/3], a=[1 -1/3].
src = "sysd = c2d(tf(1, [1 1]), 1, 'tustin'); "
assert np.allclose(val(src + "x = sysd.Numerator;").ravel(),
                   [1 / 3, 1 / 3], atol=1e-12)
assert np.allclose(val(src + "x = sysd.Denominator;").ravel(),
                   [1, -1 / 3], atol=1e-12)
# Discrete pole of stable system inside unit circle (zoh):
# 1/(s^2+2s+5) poles -1+-2i -> |z| = e^(-Ts).
src = ("sysd = c2d(tf(5, [1 2 5]), 0.1); "
       "x = abs(roots(sysd.Denominator));")
assert np.allclose(val(src).ravel(), math.exp(-0.1), atol=1e-10)
# Round trips recover the original (zoh and tustin).
for method in ("'zoh'", "'tustin'"):
    src = (f"sys = d2c(c2d(tf(2, [1 3 2]), 0.05, {method}), "
           f"{method}); x = [sys.Numerator sys.Denominator "
           "sys.Ts];")
    got = val(src).ravel()
    # numerator may carry a leading zero after conversion
    assert abs(got[-1]) < 1e-12
    den = got[-4:-1] / got[-4]
    assert np.allclose(den, [1, 3, 2], atol=1e-8), method
    numc = got[:-4]
    # DC gain = num(0)/den(0) = last coefficients ratio = 1.
    assert abs(numc[-1] / got[-2] - 1) < 1e-8

expect_error("sysd = c2d(tf(1, [1 1]), -0.1);")
expect_error("sysd = c2d(c2d(tf(1, [1 1]), 0.1), 0.1);")
expect_error("sys = d2c(tf(1, [1 1]));")
expect_error("sysd = c2d(tf(1, [1 1]), 0.1, 'bogus');")
expect_error("sys = d2c(c2d(tf(1, [1 1]), 0.1, 'foh'), 'foh');")
print("phase 309 c2d/d2c: all tests passed")
