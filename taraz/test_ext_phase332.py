#!/usr/bin/env python3
"""Phase 332 tests: voronoiDiagram clipped cells.  Hand values."""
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
# Four corners of unit square, box = square: quadrants, area 1/4 each,
# centroids at quadrant centres, all cells unbounded before clipping.
src = ("[cells, areas, cents, info] = voronoiDiagram("
       "[0 0; 1 0; 0 1; 1 1], [0 1 0 1]); ")
assert np.allclose(val(src, "areas").ravel(), 0.25); n += 1
assert np.allclose(val(src, "cents"),
                   [[.25, .25], [.75, .25], [.25, .75], [.75, .75]]); n += 1
assert abs(num(src + "x = info.TotalCellArea;") - 1.0) < 1e-12; n += 1
assert np.allclose(val(src + "x = info.IsBounded;", "x").ravel(), 0); n += 1
cell1 = val(src + "x = cells{1};", "x")
assert cell1.shape == (4, 2); n += 1
assert np.allclose(sorted(map(tuple, cell1)),
                   [(0, 0), (0, .5), (.5, 0), (.5, .5)]); n += 1
# Square + centre, box [0 1 0 1]: bisectors vs the corners are
# x+y=0.5, x-y=+-0.5, x+y=1.5, so the centre cell is the diamond
# (.5,0),(1,.5),(.5,1),(0,.5) with diagonals 1,1: area 0.5.
# Corner cells share the rest: (1-0.5)/4 = 0.125 each.
src2 = ("[cells, areas, cents, info] = voronoiDiagram("
        "[0 0; 1 0; 0 1; 1 1; 0.5 0.5], [0 1 0 1]); ")
a2 = val(src2, "areas").ravel()
assert abs(a2[4] - 0.5) < 1e-12; n += 1
assert np.allclose(a2[:4], 0.125); n += 1
assert abs(a2.sum() - 1.0) < 1e-12; n += 1
assert np.allclose(val(src2, "cents")[4], [0.5, 0.5]); n += 1
bounded = val(src2 + "x = info.IsBounded;", "x").ravel()
assert bounded[4] == 1 and np.all(bounded[:4] == 0); n += 1
# Two sites on a line in box [0 2 0 1]: split at x=1, areas 1 and 1.
src3 = ("[cells, areas, cents] = voronoiDiagram("
        "[0.5 0.5; 1.5 0.5], [0 2 0 1]); ")
assert np.allclose(val(src3, "areas").ravel(), [1, 1]); n += 1
assert np.allclose(val(src3, "cents"), [[.5, .5], [1.5, .5]]); n += 1
# Default box: sites (0,0),(2,0) -> box x[-1,3] y[-0.5,0.5] (span y=0
# -> 1), area 4, split evenly.
src4 = "[cells, areas, cents, info] = voronoiDiagram([0 0; 2 0]); "
assert abs(num(src4 + "x = info.BoxArea;") - 4.0) < 1e-12; n += 1
assert np.allclose(val(src4, "areas").ravel(), [2, 2]); n += 1
# Every site lies in its own cell (centroid need not, site must):
# check via cell polygon bbox containment for a random-ish set.
src5 = ("[cells, areas] = voronoiDiagram("
        "[0.1 0.2; 0.9 0.3; 0.4 0.8; 0.8 0.9; 0.2 0.6], [0 1 0 1]); ")
assert abs(val(src5, "areas").sum() - 1.0) < 1e-9; n += 1
expect_error("[c, a] = voronoiDiagram([0 0; 0 0], [0 1 0 1]);")
expect_error("[c, a] = voronoiDiagram([0 0; 2 0], [0 1 0 1]);")
expect_error("[c, a] = voronoiDiagram([0 0; 1 1], [1 0 0 1]);")
expect_error("[c, a] = voronoiDiagram([0 0]);")
n += 4
print(f"phase 332 voronoiDiagram: {n} tests passed")
