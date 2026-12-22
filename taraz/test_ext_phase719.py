#!/usr/bin/env python3
"""Phase 719 tests: motionplan. Hand-computed expected values."""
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


# Quintic 0->1 in T=2: midpoint q=1/2, peak velocity 15/8 * 1/2,
# peak acceleration (10/sqrt(3)) / 4.
src = "[t, q, qd, qdd, info] = motionplan([0; 1], 0.001, 'Duration', 2); "
assert abs(num(src + "x = info.totalTime;") - 2) < 1e-12
assert abs(num(src + "x = q(end);") - 1) < 1e-12
assert abs(num(src + "x = qd(end);")) < 1e-12
assert abs(num(src + "x = info.peakVelocity;") - 15 / 16) < 2e-3
assert abs(num(src + "x = info.peakAcceleration;")
           - 10 / math.sqrt(3) / 4) < 2e-3
mid = src + "x = q(round(end/2)); "
assert abs(num(mid) - 0.5) < 2e-3
# Velocity limit stretches the segment: peak 15/8/T <= 0.9375 needs
# T >= 2 exactly when Duration starts at 1.
src2 = ("[t, q, qd, qdd, info] = motionplan([0; 1], 0.01, "
        "'Duration', 1, 'MaxVelocity', 0.9375); ")
assert abs(num(src2 + "x = info.durations;") - 2) < 1e-12
# Trapezoidal by hand: distance 10, vmax 2, amax 1: ramps 2 s and
# 2 units each, cruise 6 units at 2 = 3 s, total 7 s; q(2)=2,
# q(5)=8.
src3 = ("[t, q, qd, qdd, info] = motionplan([0; 10], 0.001, "
        "'Method', 'trapezoidal', 'MaxVelocity', 2, "
        "'MaxAcceleration', 1); ")
assert abs(num(src3 + "x = info.totalTime;") - 7) < 1e-9
assert abs(num(src3 + "x = q(2001);") - 2) < 2e-3
assert abs(num(src3 + "x = q(5001);") - 8) < 2e-3
assert abs(num(src3 + "x = info.peakVelocity;") - 2) < 1e-9
# Triangular profile: distance 1, amax 1, vmax unreachable:
# t_acc = 1, total 2, peak velocity 1.
src4 = ("[t, q, qd, qdd, info] = motionplan([0; 1], 0.001, "
        "'Method', 'trapezoidal', 'MaxVelocity', 10, "
        "'MaxAcceleration', 1); ")
assert abs(num(src4 + "x = info.totalTime;") - 2) < 1e-9
assert abs(num(src4 + "x = info.peakVelocity;") - 1) < 2e-3
# Two joints synchronise: joint 2 moves twice as far, both end
# together and stop at the waypoint.
src5 = ("[t, q, qd, qdd, info] = motionplan([0 0; 1 2; 1 0], 0.01, "
        "'Duration', [1 1]); ")
assert abs(num(src5 + "x = q(end,1);") - 1) < 1e-12
assert abs(num(src5 + "x = q(end,2);")) < 1e-12
assert abs(num(src5 + "x = info.totalTime;") - 2) < 1e-12
expect_error("motionplan([0; 1], -0.1);")
expect_error("motionplan([0; 1], 0.1, 'Method', 'trapezoidal');")
expect_error("motionplan([0], 0.1);")
print("phase 719 motionplan: all tests passed")
