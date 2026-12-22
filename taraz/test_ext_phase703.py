#!/usr/bin/env python3
"""Phase 703 tests: opticalflow. Known one-pixel translation."""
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

# Gaussian blob shifted exactly +1 in x: Lucas-Kanade at the blob
# centre must report u ~ 1, v ~ 0.
src = ("[X, Y] = meshgrid(1:40, 1:40); "
       "I1 = exp(-((X-20).^2+(Y-20).^2)/50); "
       "I2 = exp(-((X-21).^2+(Y-20).^2)/50); "
       "[u, v, info] = opticalflow(I1, I2); ")
assert abs(num(src + "x = u(20, 20);") - 1) < 0.15
assert abs(num(src + "x = v(20, 20);")) < 0.05
assert num(src + "x = info.meanU;") > 0.1
assert abs(num(src + "x = info.meanV;")) < 0.02
# Identical frames: exactly zero flow everywhere.
src2 = ("[X, Y] = meshgrid(1:20, 1:20); "
        "I = exp(-((X-10).^2+(Y-10).^2)/20); "
        "[u, v, info] = opticalflow(I, I); ")
assert num(src2 + "x = info.maxMagnitude;") == 0
# Pure vertical shift gives v ~ 1 at the centre, u ~ 0.
src3 = ("[X, Y] = meshgrid(1:40, 1:40); "
        "I1 = exp(-((X-20).^2+(Y-20).^2)/50); "
        "I2 = exp(-((X-20).^2+(Y-21).^2)/50); "
        "[u, v] = opticalflow(I1, I2); ")
assert abs(num(src3 + "x = v(20, 20);") - 1) < 0.15
assert abs(num(src3 + "x = u(20, 20);")) < 0.05
expect_error("opticalflow(ones(5,5), ones(6,6));")
expect_error("opticalflow(ones(5,5), ones(5,5), 'Window', -1);")
print("phase 703 opticalflow: all tests passed")
