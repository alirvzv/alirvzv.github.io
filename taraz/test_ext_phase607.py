#!/usr/bin/env python3
"""Phase 607 tests: surfacedata. Hand-computed expected values."""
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

# Plane z = 2x + 3y on the unit square: area sqrt(1+4+9)=sqrt(14),
# volume = mean corner height 2.5, unit normal (-2,-3,1)/sqrt(14),
# slope atan(sqrt(13)), zero curvature.
src = "[v, info] = surfacedata(0:1, 0:1, [0 2; 3 5]); "
assert abs(num(src + "x = info.surfaceArea;") - math.sqrt(14)) < 1e-12
assert abs(num(src + "x = info.volume;") - 2.5) < 1e-12
assert abs(num(src + "x = v(1, 4);") + 2 / math.sqrt(14)) < 1e-9
assert abs(num(src + "x = v(1, 6);") - 1 / math.sqrt(14)) < 1e-9
assert abs(num(src + "x = info.meanSlopeDeg;")
           - math.degrees(math.atan(math.sqrt(13)))) < 1e-9
assert abs(num(src + "x = max(abs(v(:, 9)));")) < 1e-9
assert num(src + "x = info.faces;") == 2
assert abs(num(src + "x = info.areaRatio;") - math.sqrt(14)) < 1e-12
# Flat surface: area = plan area, normals straight up.
src = "[v, info] = surfacedata(0:2, 0:3, ones(4, 3) * 7); "
assert abs(num(src + "x = info.surfaceArea;") - 6) < 1e-12
assert abs(num(src + "x = info.volume;") - 42) < 1e-12
assert abs(num(src + "x = min(v(:, 6));") - 1) < 1e-12
# Bowl z = x^2+y^2 sampled on -1:1: minimum 0 at the centre.
src = "[v, info] = surfacedata(-1:1, -1:1, [2 1 2; 1 0 1; 2 1 2]); "
assert num(src + "x = info.zMin;") == 0
assert list(val(src + "x = info.zMinAt;", "x")[0]) == [0, 0]
assert num(src + "x = info.zMax;") == 2
# Unit-grid form.
src = "[v, info] = surfacedata([0 1; 1 2]); "
assert num(src + "x = size(v, 1);") == 4
expect_error("[v, i] = surfacedata(0:1, 0:1, [0 NaN; 1 2]);")
expect_error("[v, i] = surfacedata(0:2, 0:1, [0 1; 1 2]);")
print("phase 607 surfacedata: all tests passed")
