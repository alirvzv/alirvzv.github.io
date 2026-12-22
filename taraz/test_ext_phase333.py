#!/usr/bin/env python3
"""Phase 333 tests: convhulln / inconvexhull.  Hand values."""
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
# Tetrahedron legs 2: volume 8/6 = 4/3; faces: 3 right triangles
# area 2 each + equilateral side 2sqrt2 area 2sqrt3 -> 6+2sqrt3.
# Centroid = average of vertices = (0.5,0.5,0.5).
src = "[K, vol, info] = convhulln([0 0 0; 2 0 0; 0 2 0; 0 0 2]); "
assert abs(num(src + "x = vol;") - 4 / 3) < 1e-12; n += 1
assert val(src, "K").shape == (4, 3); n += 1
assert abs(num(src + "x = info.SurfaceMeasure;")
           - (6 + 2 * math.sqrt(3))) < 1e-9; n += 1
assert np.allclose(val(src + "x = info.Centroid;", "x"),
                   [[.5, .5, .5]]); n += 1
# Cube side 2 (+ centre point, not a vertex): vol 8, surface 24,
# centroid (1,1,1), 8 vertices.
cube = ("[0 0 0; 2 0 0; 0 2 0; 2 2 0; 0 0 2; 2 0 2; 0 2 2; 2 2 2; "
        "1 1 1]")
src2 = f"[K, vol, info] = convhulln({cube}); "
assert abs(num(src2 + "x = vol;") - 8) < 1e-9; n += 1
assert abs(num(src2 + "x = info.SurfaceMeasure;") - 24) < 1e-9; n += 1
assert num(src2 + "x = info.NumVertices;") == 8; n += 1
assert np.allclose(val(src2 + "x = info.Centroid;", "x"),
                   [[1, 1, 1]]); n += 1
# 2-D: unit square + centre: area 1, perimeter 4, centroid (.5,.5).
src3 = "[K, vol, info] = convhulln([0 0; 1 0; 1 1; 0 1; 0.5 0.5]); "
assert abs(num(src3 + "x = vol;") - 1) < 1e-12; n += 1
assert abs(num(src3 + "x = info.SurfaceMeasure;") - 4) < 1e-12; n += 1
assert np.allclose(val(src3 + "x = info.Centroid;", "x"),
                   [[.5, .5]]); n += 1
# 4-D unit hypercube (16 corners): hypervolume 1, boundary measure
# 8 (eight unit cubes), centroid (.5,.5,.5,.5), facets have 4 idx.
rows = []
for mask in range(16):
    rows.append(" ".join(str((mask >> k) & 1) for k in range(4)))
src4 = "[K, vol, info] = convhulln([" + "; ".join(rows) + "]); "
assert abs(num(src4 + "x = vol;") - 1) < 1e-9; n += 1
assert abs(num(src4 + "x = info.SurfaceMeasure;") - 8) < 1e-9; n += 1
assert val(src4, "K").shape[1] == 4; n += 1
assert np.allclose(val(src4 + "x = info.Centroid;", "x"),
                   [[.5, .5, .5, .5]], atol=1e-9); n += 1
assert num(src4 + "x = info.Dimension;") == 4; n += 1
# inconvexhull on triangle (0,0),(2,0),(0,2): (.5,.5) in,
# (1,1) on hypotenuse, (2,2) out, (0,0) on vertex.
src5 = ("[inn, on] = inconvexhull([0 0; 2 0; 0 2], "
        "[0.5 0.5; 1 1; 2 2; 0 0]); ")
assert val(src5, "inn").ravel().tolist() == [True, True, False, True]
n += 1
assert val(src5, "on").ravel().tolist() == [False, True, False, True]
n += 1
expect_error("[K, v] = convhulln([0 0; 1 1; 2 2]);")
expect_error("[K, v] = convhulln([0 0 0; 1 0 0; 0 1 0]);")
expect_error("[i, o] = inconvexhull([0 0; 2 0; 0 2], [1 1 1]);")
n += 3
print(f"phase 333 convhulln: {n} tests passed")
