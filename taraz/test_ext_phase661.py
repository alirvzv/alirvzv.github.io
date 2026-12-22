#!/usr/bin/env python3
"""Phase 661 tests: gispoints. Hand-computed square at the equator."""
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


# Square of side 1 degree at the equator: side = pi/180 * 6371.0088 km.
side = math.radians(1) * 6371.0088
src = ("[info, Z, gx, gy] = gispoints([-0.5 -0.5 0.5 0.5], "
       "[-0.5 0.5 -0.5 0.5], 'Values', [1 1 -1 -1], 'Grid', [3 3]); ")
assert abs(num(src + "x = info.meanLat;")) < 1e-12
assert abs(num(src + "x = info.meanLon;")) < 1e-12
assert abs(num(src + "x = info.hullAreaKm2;") - side ** 2) < 1e-6
assert abs(num(src + "x = info.hullPerimeterKm;") - 4 * side) < 1e-6
assert abs(num(src + "x = info.standardDistanceKm;")
           - side / math.sqrt(2)) < 1e-6
assert abs(num(src + "x = info.meanNearestKm;") - side) < 1e-6
# Clark-Evans with a study area of (2 side)^2: expected NN = side/2.
src_a = ("info = gispoints([-0.5 -0.5 0.5 0.5], [-0.5 0.5 -0.5 0.5], "
         f"'AreaKm2', {4 * side ** 2}); ")
assert abs(num(src_a + "x = info.expectedNearestKm;") - side / 2) < 1e-6
assert abs(num(src_a + "x = info.clarkEvansR;") - 2.0) < 1e-9
# Moran's I, inverse-distance weights, hand-summed over the square:
# clustered south/north values beat the checkerboard.
assert abs(num(src + "x = info.moransI;") - (-0.2612038749637414)) < 1e-9
src_c = ("info = gispoints([-0.5 -0.5 0.5 0.5], [-0.5 0.5 -0.5 0.5], "
         "'Values', [1 -1 -1 1]); ")
assert abs(num(src_c + "x = info.moransI;") - (-0.47759225007251715)) < 1e-9
assert abs(num(src + "x = info.moransExpected;") - (-1 / 3)) < 1e-12
# IDW grid: corners reproduce data exactly, centre is the mean (0).
Z = val(src, "Z")
assert Z.shape == (3, 3)
assert abs(Z[0, 0] - 1) < 1e-12 and abs(Z[0, 2] - 1) < 1e-12
assert abs(Z[2, 0] - (-1)) < 1e-12 and abs(Z[2, 2] - (-1)) < 1e-12
assert abs(Z[1, 1]) < 1e-12
gx = val(src, "gx")
assert abs(gx[0, 0] + side / 2) < 1e-6 and abs(gx[0, 2] - side / 2) < 1e-6
# No values: Moran and grid are NaN, geometry still reported.
src_n = "[info, Z] = gispoints([35.7 35.9 35.5], [51.4 51.6 51.2]); "
assert math.isnan(num(src_n + "x = info.moransI;"))
assert math.isnan(float(val(src_n, "Z")[0, 0]))
assert num(src_n + "x = info.n;") == 3
expect_error("info = gispoints([35 36], [51 52]);")
expect_error("info = gispoints([35 36 95], [51 52 53]);")
expect_error("info = gispoints([35 36 37], [51 52]);")
expect_error("info = gispoints([35 36 37], [51 52 53], 'Values', [1 2]);")
expect_error("info = gispoints([35 36 37], [51 52 53], 'Power', 0);")
print("phase 661 gispoints: all tests passed")
