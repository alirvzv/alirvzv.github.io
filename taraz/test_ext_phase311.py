#!/usr/bin/env python3
"""Phase 311 tests: sysbandwidth, dcgain, damp."""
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

# sysbandwidth 1/(s+1) = 1 rad/s exactly; 1/(s/2+1) form
# 2/(s+2) -> 2.
assert abs(num("x = sysbandwidth(tf(1, [1 1]));") - 1) < 1e-10
assert abs(num("x = sysbandwidth(tf(2, [1 2]));") - 2) < 1e-10
# Second order 1/(s^2+s+1): |G(jw)|^2 = 1/((1-w^2)^2+w^2) = 1/2
# -> w^4 - w^2 - 1 = 0 -> w = sqrt((1+sqrt(5))/2).
wb = math.sqrt((1 + math.sqrt(5)) / 2)
assert abs(num("x = sysbandwidth(tf(1, [1 1 1]));") - wb) < 1e-9
# Pure gain never drops: Inf.
assert math.isinf(num("x = sysbandwidth(tf(3, 1));"))

# dcgain: plain, integrator Inf, differentiator 0, double
# integrator sign.
assert num("x = dcgain(tf(2, [1 1]));") == 2
assert math.isinf(num("x = dcgain(tf(1, [1 0]));"))
assert num("x = dcgain(tf([1 0], [1 1]));") == 0
assert num("x = dcgain(tf(-1, [1 0 0]));") == -math.inf

# damp 1/(s^2+s+1): wn=1, zeta=0.5, poles -0.5+-i*sqrt(3)/2.
src = "[wn, zeta, p] = damp(tf(1, [1 1 1])); "
assert np.allclose(val(src + "x = wn;").ravel(), [1, 1])
assert np.allclose(val(src + "x = zeta;").ravel(), [0.5, 0.5])
p = val(src + "x = p;").ravel()
assert np.allclose(sorted(p.imag),
                   [-math.sqrt(3) / 2, math.sqrt(3) / 2])
# damp of a pole vector and of a matrix agree; real stable
# pole zeta=1, unstable zeta=-1.
src = "[wn, zeta, p] = damp([-2 1]); x = [wn zeta];"
assert np.allclose(val(src), [[1, -1], [2, 1]])
src = "[wn, zeta, p] = damp([-1 0; 0 -3]); x = wn;"
assert np.allclose(val(src).ravel(), [1, 3])

expect_error("x = sysbandwidth(tf(1, [1 0]));")
expect_error("x = sysbandwidth(tf([1 0], [1 1]));")
expect_error("[wn, zeta, p] = damp([1 2; 3 4; 5 6]);")
print("phase 311 sysbandwidth/dcgain/damp: all tests passed")
