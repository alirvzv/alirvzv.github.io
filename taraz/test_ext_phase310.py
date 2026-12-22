#!/usr/bin/env python3
"""Phase 310 tests: step, initial. Closed-form references."""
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

# 1/(s+1): y = 1 - e^-t exactly at sample points.
src = "[y, t] = step(tf(1, [1 1]), 0:0.5:3); x = y;"
t = np.arange(0, 3.01, 0.5)
assert np.allclose(val(src).ravel(), 1 - np.exp(-t), atol=1e-12)
# Characteristics: no overshoot, steady state 1, settling
# (2% band) at t = ln(50) = 3.912, rise 10-90% = ln(9)=2.197.
src = "[y, t, info] = step(tf(1, [1 1])); "
assert abs(num(src + "x = info.Overshoot;")) < 1e-9
assert abs(num(src + "x = info.SteadyState;") - 1) < 1e-12
assert abs(num(src + "x = info.SettlingTime;")
           - math.log(50)) < 0.05
assert abs(num(src + "x = info.RiseTime;") - math.log(9)) < 0.05
# Second order zeta=0.5, wn=1: overshoot exp(-pi*z/sqrt(1-z^2))
# = 16.30%, peak time pi/sqrt(1-z^2) = 3.628.
src = "[y, t, info] = step(tf(1, [1 1 1])); "
ov = math.exp(-math.pi * 0.5 / math.sqrt(0.75)) * 100
assert abs(num(src + "x = info.Overshoot;") - ov) < 0.2
assert abs(num(src + "x = info.PeakTime;")
           - math.pi / math.sqrt(0.75)) < 0.05
# Gain 2 system settles at 2; biproper starts at D.
src = "[y, t, info] = step(tf(2, [1 1]), 0:0.1:8); "
assert abs(num(src + "x = info.SteadyState;") - 2) < 1e-12
src = "[y, t] = step(tf([1 2], [1 1]), 0:0.5:2); x = y(1);"
assert abs(num(src) - 1) < 1e-12
# Integrator step is a ramp.
src = "[y, t] = step(tf(1, [1 0]), 0:0.5:2); x = y;"
assert np.allclose(val(src).ravel(), np.arange(0, 2.01, 0.5),
                   atol=1e-12)

# initial: diag(-1,-2), C=[1 1], x0=[1;1] -> e^-t + e^-2t.
src = ("[y, t] = initial([-1 0; 0 -2], [1 1], [1; 1], "
       "0:0.5:2); x = y;")
t = np.arange(0, 2.01, 0.5)
assert np.allclose(val(src).ravel(),
                   np.exp(-t) + np.exp(-2 * t), atol=1e-12)
# Oscillator: A=[0 1;-1 0], C=[1 0], x0=[1;0] -> cos t.
src = ("[y, t] = initial([0 1; -1 0], [1 0], [1; 0], "
       "0:0.25:3); x = y;")
t = np.arange(0, 3.01, 0.25)
assert np.allclose(val(src).ravel(), np.cos(t), atol=1e-12)

expect_error("[y, t] = step(tf([1 0], 1));")
expect_error("[y, t] = initial([-1 0; 0 -2], [1 1], [1; 1; 1]);")
expect_error("[y, t] = step(tf(1, [1 1]), [0 0 1]);")
print("phase 310 step/initial: all tests passed")
