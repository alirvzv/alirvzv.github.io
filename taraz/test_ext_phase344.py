#!/usr/bin/env python3
"""Phase 344 tests: bwlabel / bwconncomp / regionprops."""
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
# Checkerboard corners: 8-connectivity joins diagonals through the
# centre pixel -> 1 component; 4-connectivity -> 5 isolated.
cb = "[1 0 1; 0 1 0; 1 0 1]"
src = f"[L, num] = bwlabel({cb}, 8); "
assert num(src + "x = num;") == 1; n += 1
src2 = f"[L, num] = bwlabel({cb}, 4); "
assert num(src2 + "x = num;") == 5; n += 1
assert val(src2, "L").tolist() == [[1, 0, 2], [0, 3, 0], [4, 0, 5]]
n += 1
# Two blobs.
src3 = "[L, num] = bwlabel([1 1 0 0; 1 0 0 1; 0 0 1 1], 4); "
assert num(src3 + "x = num;") == 2; n += 1
assert val(src3, "L").tolist() == [[1, 1, 0, 0], [1, 0, 0, 2],
                                   [0, 0, 2, 2]]; n += 1
# bwconncomp pixel indices column-major: blob1 pixels (1,1),(2,1),
# (1,2) in 3-row image -> linear 1,2,4.
src4 = "CC = bwconncomp([1 1 0 0; 1 0 0 1; 0 0 1 1], 4); "
assert num(src4 + "x = CC.NumObjects;") == 2; n += 1
assert sorted(val(src4 + "x = CC.PixelIdxList{1};", "x")
              .ravel().tolist()) == [1, 2, 4]; n += 1
# regionprops: 2x2 square at top-left + single pixel at (3,3).
src5 = "stats = regionprops([1 1 0; 1 1 0; 0 0 2]); "
assert num(src5 + "x = stats(1).Area;") == 4; n += 1
assert np.allclose(val(src5 + "x = stats(1).Centroid;", "x"),
                   [[1.5, 1.5]]); n += 1
assert np.allclose(val(src5 + "x = stats(1).BoundingBox;", "x"),
                   [[0.5, 0.5, 2, 2]]); n += 1
assert num(src5 + "x = stats(1).Perimeter;") == 8; n += 1
assert num(src5 + "x = stats(1).Extent;") == 1; n += 1
assert abs(num(src5 + "x = stats(1).EquivDiameter;")
           - math.sqrt(16 / math.pi)) < 1e-12; n += 1
assert abs(num(src5 + "x = stats(1).Solidity;") - 1) < 1e-12; n += 1
assert num(src5 + "x = stats(2).Area;") == 1; n += 1
assert num(src5 + "x = stats(2).Perimeter;") == 4; n += 1
# Rectangle 2 rows x 6 cols: major axis along x, orientation 0,
# major > minor; extent 1.  mu20 = var of 1..6 + 1/12 = 35/12+1/12=3
# -> major = 4*sqrt3.  mu02 = 0.25+1/12=1/3 -> minor=4/sqrt3.
src6 = "stats = regionprops(ones(2, 6)); "
assert abs(num(src6 + "x = stats(1).MajorAxisLength;")
           - 4 * math.sqrt(3)) < 1e-9; n += 1
assert abs(num(src6 + "x = stats(1).MinorAxisLength;")
           - 4 / math.sqrt(3)) < 1e-9; n += 1
assert abs(num(src6 + "x = stats(1).Orientation;")) < 1e-9; n += 1
# Vertical rectangle: orientation 90 (or -90 boundary -> 90).
src7 = "stats = regionprops(ones(6, 2)); "
assert abs(abs(num(src7 + "x = stats(1).Orientation;")) - 90) < 1e-9
n += 1
# L tromino solidity: area 3, hull of corners is pentagon area 3.5
# -> solidity 3/3.5.
src8 = "stats = regionprops([1 0; 1 1]); "
assert abs(num(src8 + "x = stats(1).Solidity;") - 3 / 3.5) < 1e-9
n += 1
# Eccentricity of square ~0, of long rectangle near 1.
assert num(src5 + "x = stats(1).Eccentricity;") < 1e-9; n += 1
assert num(src6 + "x = stats(1).Eccentricity;") > 0.9; n += 1
expect_error("[L, n] = bwlabel([1 0; 0 1], 6);"); n += 1
expect_error("stats = regionprops([1 -1; 0 2]);"); n += 1
print(f"phase 344 bwlabel/regionprops: {n} tests passed")
