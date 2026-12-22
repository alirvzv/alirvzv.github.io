#!/usr/bin/env python3
"""Phase 334 tests: inpolygon / triangulatePolygon /
minboundcircle.  Hand-computed values."""
import math

import numpy as np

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


n = 0
# Concave arrow/chevron polygon; (1,0.5) in, (1,1.5) in the notch
# (out), (2,1) on vertex, (0,1) on edge, (3,1) out.
src = ("[inn, on] = inpolygon([1; 1; 2; 0; 3], [0.5; 1.5; 1; 1; 1], "
       "[0 2 2 1 0], [0 0 2 1 2]); ")
assert val(src, "inn").ravel().tolist() == \
    [True, False, True, True, False]; n += 1
assert val(src, "on").ravel().tolist() == \
    [False, False, True, True, False]; n += 1
# Matrix form + hole: outer [0,4]^2, hole [1,3]^2 (NaN separated).
src2 = ("[inn, on] = inpolygon([0.5 0.5; 2 2; 1 2; 5 5], "
        "[0 0; 4 0; 4 4; 0 4; nan nan; 1 1; 3 1; 3 3; 1 3]); ")
assert val(src2, "inn").ravel().tolist() == \
    [True, False, True, False]; n += 1
assert val(src2, "on").ravel().tolist() == \
    [False, False, True, False]; n += 1
# triangulatePolygon: chevron above has area 3 (4 square - notch
# triangle base2 height1 =1); 5 vertices -> 3 triangles summing to 3.
src3 = "[T, info] = triangulatePolygon([0 0; 2 0; 2 2; 1 1; 0 2]); "
assert val(src3, "T").shape == (3, 3); n += 1
assert abs(num(src3 + "x = info.PolygonArea;") - 3) < 1e-12; n += 1
assert abs(num(src3 + "x = info.TotalArea;") - 3) < 1e-12; n += 1
# Clockwise input gives the same area; indices stay in 1..5.
src4 = "[T, info] = triangulatePolygon([0 2; 1 1; 2 2; 2 0; 0 0]); "
assert abs(num(src4 + "x = info.TotalArea;") - 3) < 1e-12; n += 1
T4 = val(src4, "T")
assert T4.min() >= 1 and T4.max() <= 5; n += 1
# L-shape area 3, 6 vertices -> 4 triangles.
src5 = ("[T, info] = triangulatePolygon("
        "[0 0; 2 0; 2 1; 1 1; 1 2; 0 2]); ")
assert val(src5, "T").shape == (4, 3); n += 1
assert abs(num(src5 + "x = info.TotalArea;") - 3) < 1e-12; n += 1
# minboundcircle: right triangle -> hypotenuse diameter, centre
# (1,0) r=1 for (0,0),(2,0),(1,1)?? (1,1) is on circle centre (1,0)
# r 1 yes.  Support = all three.
src6 = "[c, r, info] = minboundcircle([0 0; 2 0; 1 1]); "
assert np.allclose(val(src6, "c"), [[1, 0]]); n += 1
assert abs(num(src6 + "x = r;") - 1) < 1e-12; n += 1
assert sorted(val(src6 + "x = info.SupportIndices;", "x").ravel()) == \
    [1, 2, 3]; n += 1
# Equilateral side 2: circumradius 2/sqrt3, centre (1, 1/sqrt3).
src7 = "[c, r] = minboundcircle([0 0; 2 0; 1 1.7320508075688772]); "
assert abs(num(src7 + "x = r;") - 2 / math.sqrt(3)) < 1e-12; n += 1
assert np.allclose(val(src7, "c"), [[1, 1 / math.sqrt(3)]],
                   atol=1e-12); n += 1
# Obtuse set: farthest pair (0,0)-(4,0) determines, r=2 centre (2,0);
# interior points (1,0.5),(3,-0.5) inside.
src8 = "[c, r, info] = minboundcircle([0 0; 4 0; 1 0.5; 3 -0.5]); "
assert np.allclose(val(src8, "c"), [[2, 0]]); n += 1
assert abs(num(src8 + "x = r;") - 2) < 1e-12; n += 1
assert sorted(val(src8 + "x = info.SupportIndices;", "x").ravel()) == \
    [1, 2]; n += 1
# Single point: radius 0.
src9 = "[c, r] = minboundcircle([3 4]); "
assert np.allclose(val(src9, "c"), [[3, 4]]); n += 1
assert num(src9 + "x = r;") == 0; n += 1
expect_error("[T, i] = triangulatePolygon([0 0; 2 2; 2 0; 0 2]);")
expect_error("[inn, on] = inpolygon([1; 2], [1], [0 1 1], [0 0 1]);")
expect_error("[c, r] = minboundcircle([0 0 0; 1 1 1]);")
n += 3
print(f"phase 334 inpolygon: {n} tests passed")
