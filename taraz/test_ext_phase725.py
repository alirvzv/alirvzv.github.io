#!/usr/bin/env python3
"""Phase 725 tests: drone. Hand-computed expected values."""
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


# Hover at the start point is an exact equilibrium: thrust mg,
# no motion, each motor carries mg/4.
src = "[t, state, info] = drone([0 0 1], 'Duration', 2); "
assert abs(num(src + "x = info.hoverThrust;") - 9.81) < 1e-12
assert num(src + "x = info.finalError;") < 1e-9
assert abs(num(src + "x = info.motorThrusts(1);") - 9.81 / 4) < 1e-6
assert num(src + "x = info.maxTilt;") < 1e-9
# Step to (1,0,1) settles within 5 cm well before 10 s, tilting
# toward the target but inside the tilt limit.
src2 = "[t, state, info] = drone([1 0 1]); "
assert num(src2 + "x = info.finalError;") < 0.01
assert num(src2 + "x = info.settlingTime;") < 10
assert 0 < num(src2 + "x = info.maxTilt;") <= 0.6 + 1e-9
# Constant wind: integral action removes the steady error; without
# it the offset is about F/(m*Kp) = 1/3 m in x.
src3 = ("[t, state, info] = drone([0 0 1], 'Wind', [1 0 0], "
        "'Duration', 15); ")
assert num(src3 + "x = info.finalError;") < 0.02
src4 = ("[t, state, info] = drone([0 0 1], 'Wind', [1 0 0], "
        "'Duration', 15, 'PositionGains', [3 0 2.8]); ")
assert abs(num(src4 + "x = info.finalPosition(1);") - 1 / 3) < 0.1
# Waypoints are visited in order.
src5 = ("[t, state, info] = drone([1 0 1; 1 1 2], "
        "'Duration', 15); ")
assert num(src5 + "x = info.waypointsReached;") == 2
assert num(src5 + "x = info.finalError;") < 0.05
expect_error("drone([1 0]);")
expect_error("drone([1 0 1], 'Mass', 0);")
expect_error("drone([1 0 1], 'MaxTilt', 2);")
print("phase 725 drone: all tests passed")
