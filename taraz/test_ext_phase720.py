#!/usr/bin/env python3
"""Phase 720 tests: pidrobot. Hand-computed expected values."""
import math

from mr import run_source, EvalError


def val(src, var):
    return run_source(src).env[var]


def num(src, var="x"):
    return float(val(src, var)[0, 0])


def expect_error(src):
    try:
        run_source(src)
    except EvalError:
        return
    raise AssertionError(f"expected EvalError: {src}")


# P-only, J=1, no damping/gravity, Kp=4, r=1: y = 1 - cos(2t),
# peak 2 (100% overshoot), y(pi/2) = 2, y(pi) = 0.
src = ("[t, y, u, info] = pidrobot(4, 0, 0, 'Damping', 0, "
       "'Duration', 4, 'Dt', 0.0005); ")
assert abs(num(src + "x = info.maxOutput;") - 2) < 2e-3
assert abs(num(src + "x = info.overshootPercent;") - 100) < 0.5
idx = int(round((math.pi / 2) / 0.0005)) + 1
assert abs(num(src + f"x = y({idx});") - 2) < 2e-3
# Well-tuned PID with gravity settles with no steady-state error
# (integral action cancels the gravity torque at y = 1).
src2 = ("[t, y, u, info] = pidrobot(30, 20, 6, 'Gravity', 5, "
        "'Damping', 0.5, 'Duration', 8, 'Dt', 0.001); ")
assert abs(num(src2 + "x = info.steadyStateError;")) < 1e-3
assert num(src2 + "x = info.settlingTime;") < 8
# P-only with gravity keeps a steady error: equilibrium solves
# Kp(1-y) = g sin(y); Kp=10, g=5 gives y near 0.72, error > 0.2.
src3 = ("[t, y, u, info] = pidrobot(10, 0, 3, 'Gravity', 5, "
        "'Damping', 0.5, 'Duration', 8, 'Dt', 0.001); ")
assert num(src3 + "x = info.steadyStateError;") > 0.2
# Saturation caps the control exactly.
src4 = ("[t, y, u, info] = pidrobot(50, 10, 5, 'UMax', 3, "
        "'Duration', 5, 'Dt', 0.001); ")
assert abs(num(src4 + "x = info.maxControl;") - 3) < 1e-12
# Anti-windup reduces overshoot in the saturated case.
base = ("'UMax', 3, 'Duration', 8, 'Dt', 0.001, 'Damping', 0.2); ")
on = num("[t, y, u, info] = pidrobot(50, 30, 5, " + base
         + "x = info.overshootPercent;")
off = num("[t, y, u, info] = pidrobot(50, 30, 5, 'AntiWindup', 0, "
          + base + "x = info.overshootPercent;")
assert on < off, (on, off)
# Constant disturbance torque is rejected by integral action.
src5 = ("[t, y, u, info] = pidrobot(30, 20, 6, 'Disturbance', 2, "
        "'DisturbanceTime', 3, 'Duration', 10, 'Dt', 0.001); ")
assert abs(num(src5 + "x = info.steadyStateError;")) < 1e-3
expect_error("pidrobot(-1, 0, 0);")
expect_error("pidrobot(1, 0, 0, 'Inertia', 0);")
expect_error("pidrobot(1, 0, 0, 'DerivativeFilter', 1);")
print("phase 720 pidrobot: all tests passed")
