#!/usr/bin/env python3
"""Phase 615 tests: radarplot. Hand-computed expected values."""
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

# Four axes at full value: diamond with unit vertices, area 2,
# perimeter 4*sqrt(2), centroid origin, area share 1.
src = "[normX, info] = radarplot([10 10 10 10], 'MaxValue', 10); "
assert abs(num(src + "x = info.stats(1, 2);") - 2) < 1e-12
assert abs(num(src + "x = info.stats(1, 3);")
           - 4 * math.sqrt(2)) < 1e-12
assert abs(num(src + "x = info.stats(1, 4);")) < 1e-12
assert abs(num(src + "x = info.areaShare(1);") - 1) < 1e-12
assert abs(num(src + "x = info.fullArea;") - 2) < 1e-12
# Half values quarter the area.
src = "[normX, info] = radarplot([5 5 5 5], 'MaxValue', 10); "
assert abs(num(src + "x = info.stats(1, 2);") - 0.5) < 1e-12
assert abs(num(src + "x = normX(1, 1);") - 0.5) < 1e-12
# First axis points straight up; angles go clockwise from 90.
src = "[normX, info] = radarplot([8 6 9 5; 5 7 6 8], 'MaxValue', 10); "
assert abs(num(src + "x = info.axisEndpoints(1, 1);")) < 1e-12
assert abs(num(src + "x = info.axisEndpoints(1, 2);") - 1) < 1e-12
assert list(val(src + "x = info.anglesDeg;", "x")[0]) == \
    [90, 0, -90, -180]
assert num(src + "x = numel(info.gridRings);") == 4
assert num(src + "x = numel(info.polygons);") == 2
# Data-driven axis maxima when MaxValue is absent.
src = "[normX, info] = radarplot([8 6 9; 4 12 3]); "
assert list(val(src + "x = info.axisMax;", "x")[0]) == [8, 12, 9]
assert abs(num(src + "x = normX(2, 2);") - 1) < 1e-12
# MinValue floor shifts the scale: (5-0)/(10-0) with floor -10
# gives (5+10)/20 = 0.75.
src = ("[normX, info] = radarplot([5 5 5], 'MaxValue', 10, "
       "'MinValue', -10); ")
assert abs(num(src + "x = normX(1, 1);") - 0.75) < 1e-12
expect_error("[n, i] = radarplot([1 2]);")
expect_error("[n, i] = radarplot([1 -2 3]);")
expect_error("[n, i] = radarplot([1 2 3], 'MaxValue', [1 2]);")
print("phase 615 radarplot: all tests passed")
