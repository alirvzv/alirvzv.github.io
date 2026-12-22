#!/usr/bin/env python3
"""Phase 610 tests: polarplot. Hand-computed expected values."""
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

# Circle r=2: arc 4*pi, sector area 0.5*int(4 dtheta)=4*pi,
# polygon area ~4*pi, centroid at the origin, closed.
src = "[data, info] = polarplot(linspace(0, 2*pi, 721), 2*ones(1, 721)); "
assert abs(num(src + "x = info.arcLength;") - 4 * math.pi) < 0.01
assert abs(num(src + "x = info.sectorArea;") - 4 * math.pi) < 1e-9
assert abs(num(src + "x = info.polygonArea;") - 4 * math.pi) < 0.01
assert abs(num(src + "x = info.centroid(1);")) < 1e-9
assert abs(num(src + "x = info.centroid(2);")) < 1e-9
assert num(src + "x = info.closureGap;") < 1e-9
assert list(val(src + "x = info.rTicks;", "x")[0]) == \
    [0, 0.5, 1, 1.5, 2]
# Degrees: (0 deg, 1) -> (1,0); (90 deg, 1) -> (0,1).
src = "[data, info] = polarplot([0 90], [1 1], 'Degrees', 1); "
assert abs(num(src + "x = data(2, 3);")) < 1e-12
assert abs(num(src + "x = data(2, 4);") - 1) < 1e-12
assert abs(num(src + "x = info.thetaSpanDeg;") - 90) < 1e-12
# Negative r flips through the origin: (0, -1) -> (-1, 0).
src = "[data, info] = polarplot([0 0], [1 -1]); "
assert num(src + "x = data(2, 3);") == -1
assert abs(num(src + "x = info.arcLength;") - 2) < 1e-12
# Archimedean spiral r=theta: sector area 0.5*int(theta^2)= (2pi)^3/6.
src = ("t = linspace(0, 2*pi, 2001); "
       "[data, info] = polarplot(t, t); ")
assert abs(num(src + "x = info.sectorArea;")
           - (2 * math.pi) ** 3 / 6) < 0.01
expect_error("[d, i] = polarplot([0 1], [1 2 3]);")
expect_error("[d, i] = polarplot([0 NaN], [1 2]);")
print("phase 610 polarplot: all tests passed")
