#!/usr/bin/env python3
"""Phase 308 tests: nichols, rlocus."""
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

# nichols 1/(s+1) at w=1: |G|=1/sqrt(2) -> -3.0103 dB, -45 deg.
src = "[m, p, w] = nichols(tf(1, [1 1]), [0 1]); "
assert abs(num(src + "x = m(2);") - (-10 * math.log10(2))) < 1e-10
assert abs(num(src + "x = p(2);") + 45) < 1e-10
assert abs(num(src + "x = m(1);")) < 1e-12
# Integrator 1/s at w=2: -6.0206 dB, -90 deg.
src = "[m, p, w] = nichols(tf(1, [1 0]), 2); "
assert abs(num(src + "x = m;") + 20 * math.log10(2)) < 1e-10
assert abs(num(src + "x = p;") + 90) < 1e-10
# Phase unwraps past -180: 1/(s+1)^3 at w=10 ~ -3*84.29 deg.
src = "[m, p, w] = nichols(tf(1, [1 3 3 1])); x = p(end);"
assert num(src) < -260

# rlocus 1/(s(s+1)): char s^2+s+k; k=0 roots {0,-1},
# k=0.25 double root -0.5, k=1 roots -0.5 +- i*sqrt(3)/2.
r = val("[r, k] = rlocus(tf(1, [1 1 0]), [0 0.25 1]); x = r;")
assert r.shape == (2, 3)
assert np.allclose(sorted(r[:, 0].real), [-1, 0], atol=1e-10)
assert np.allclose(r[:, 1], [-0.5, -0.5], atol=1e-8)
assert np.allclose(sorted(r[:, 2].imag),
                   [-math.sqrt(3) / 2, math.sqrt(3) / 2],
                   atol=1e-10)
assert np.allclose(r[:, 2].real, [-0.5, -0.5], atol=1e-10)
# Breakaway/asymptote sanity: large k poles go to +-i inf,
# real part stays -0.5 (centroid (0-1)/2).
r = val("[r, k] = rlocus(tf(1, [1 1 0]), 100); x = r;")
assert np.allclose(r.real.ravel(), [-0.5, -0.5], atol=1e-8)
assert abs(abs(r[0, 0].imag) - math.sqrt(100 - 0.25)) < 1e-8
# Default gain grid starts at 0.
assert num("[r, k] = rlocus(tf(1, [1 1])); x = k(1);") == 0

expect_error("[m, p, w] = nichols(tf(1, [1 1]), -1);")
expect_error("[r, k] = rlocus(tf([1 0], 1), 1);")
expect_error("[r, k] = rlocus(tf(2, 1), 1);")
print("phase 308 nichols/rlocus: all tests passed")
