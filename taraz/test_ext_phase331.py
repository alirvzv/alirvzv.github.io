#!/usr/bin/env python3
"""Phase 331 tests: delaunayTriangulation / pointLocation /
circumcenter.  Hand-computed expected values."""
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
# Unit square + centre: 4 triangles each area 0.25, total = hull = 1.
# Euler: E = 3n - 3 - h = 15 - 3 - 4 = 8 edges.
src = ("[T, info] = delaunayTriangulation("
       "[0 0; 1 0; 1 1; 0 1; 0.5 0.5]); ")
assert val(src, "T").shape == (4, 3); n += 1
assert num(src + "x = info.NumTriangles;") == 4; n += 1
assert num(src + "x = info.NumEdges;") == 8; n += 1
assert abs(num(src + "x = info.HullArea;") - 1.0) < 1e-12; n += 1
assert abs(num(src + "x = info.TotalArea;") - 1.0) < 1e-12; n += 1
assert abs(num(src + "x = info.MinArea;") - 0.25) < 1e-12; n += 1
# Each triangle: sides 1, sqrt(.5), sqrt(.5); q = 4*sqrt3*.25/(1+.5+.5)
assert abs(num(src + "x = info.MeanQuality;")
           - math.sqrt(3) / 2) < 1e-12; n += 1
assert sorted(val(src + "x = info.HullIndices;", "x").ravel()) == \
    [1, 2, 3, 4]; n += 1
# Equilateral triangle side 1: quality exactly 1, area sqrt(3)/4.
src2 = ("[T, info] = delaunayTriangulation("
        "[0 0; 1 0; 0.5 0.8660254037844386]); ")
assert abs(num(src2 + "x = info.MinQuality;") - 1.0) < 1e-12; n += 1
assert abs(num(src2 + "x = info.TotalArea;")
           - math.sqrt(3) / 4) < 1e-12; n += 1
# pointLocation: centroid of (0,0),(3,0),(0,3) has bary 1/3 each.
src3 = ("[ti, bary] = pointLocation([0 0; 3 0; 0 3], [1 2 3], "
        "[1 1; 2 2; 0 0]); ")
ti = val(src3, "ti").ravel()
bary = val(src3, "bary")
assert ti[0] == 1 and np.allclose(bary[0], 1 / 3); n += 1
assert ti[1] == 0 and np.all(np.isnan(bary[1])); n += 1  # outside
assert ti[2] == 1 and np.allclose(bary[2], [1, 0, 0]); n += 1  # vertex
# Reconstruction: bary weights rebuild the query point.
assert np.allclose(bary[0] @ np.array([[0., 0.], [3., 0.], [0., 3.]]),
                   [1, 1]); n += 1
# circumcenter: right triangle (0,0),(2,0),(0,2): centre (1,1), R=sqrt2.
src4 = "[C, R] = circumcenter([0 0; 2 0; 0 2], [1 2 3]); "
assert np.allclose(val(src4, "C"), [[1, 1]]); n += 1
assert abs(num(src4 + "x = R;") - math.sqrt(2)) < 1e-12; n += 1
# Equilateral side 2: R = 2/sqrt(3), centre at centroid height 1/sqrt3.
src5 = ("[C, R] = circumcenter([0 0; 2 0; 1 1.7320508075688772], "
        "[1 2 3]); ")
assert abs(num(src5 + "x = R;") - 2 / math.sqrt(3)) < 1e-12; n += 1
assert np.allclose(val(src5, "C"), [[1, 1 / math.sqrt(3)]],
                   atol=1e-12); n += 1
expect_error("[T, info] = delaunayTriangulation([0 0; 1 1; 2 2]);")
expect_error("[T, info] = delaunayTriangulation([0 0; 1 0; 1 0]);")
expect_error("[ti, b] = pointLocation([0 0; 1 0; 0 1], [1 2 9], [0 0]);")
expect_error("[C, R] = circumcenter([0 0; 1 1; 2 2], [1 2 3]);")
n += 4
print(f"phase 331 delaunayTriangulation: {n} tests passed")
