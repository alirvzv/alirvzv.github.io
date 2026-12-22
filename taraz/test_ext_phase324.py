#!/usr/bin/env python3
"""Phase 324 tests: paretofront. Hand-computed front / hypervolume."""
import math

from mr import run_source, EvalError


def val(src, var):
    return run_source(src).env[var]


def expect_error(src):
    try:
        run_source(src)
    except EvalError:
        return
    raise AssertionError(f"expected EvalError: {src}")

# Points (1,4),(2,2),(4,1) nondominated; (3,3) dominated by (2,2).
# Hypervolume vs ref (5,5): rectangles union =
# (5-1)*(5-4) + (5-2)*(4-2) + (5-4)*(2-1) = 4+6+1 = 11.
src = "[idx, info] = paretofront([1 4; 2 2; 4 1; 3 3], [5 5]); "
idx = val(src + "x = idx;", "x").ravel()
assert list(idx) == [1, 2, 3]
assert abs(float(val(src + "x = info.hypervolume;", "x")[0, 0])
           - 11) < 1e-12
assert list(val(src + "x = info.ideal;", "x").ravel()) == [1, 1]
assert list(val(src + "x = info.nadir;", "x").ravel()) == [4, 4]
assert float(val(src + "x = info.nDominated;", "x")[0, 0]) == 1
# Crowding: boundary points Inf; middle (2,2):
# (4-1)/(4-1) + (4-1)/(4-1) = 2.
crowd = val(src + "x = info.crowding;", "x").ravel()
assert math.isinf(crowd[0]) and abs(crowd[1] - 2) < 1e-12
assert math.isinf(crowd[2])
# Duplicates kept once (first occurrence).
idx2 = val("idx = paretofront([1 4; 1 4; 4 1], [5 5]); x = idx;",
           "x").ravel()
assert list(idx2) == [1, 3]
# 3D hypervolume by hand: single point (1,1,1), ref (3,3,3):
# volume 2^3 = 8. Two points (1,2,2),(2,1,2) ref (3,3,3):
# each box 2*1*1=2, overlap box x[2,3] y[2,3] z[2,3] = 1,
# union = 3.
hv1 = float(val("[i, info] = paretofront([1 1 1], [3 3 3]); "
                "x = info.hypervolume;", "x")[0, 0])
assert abs(hv1 - 8) < 1e-12
hv2 = float(val("[i, info] = paretofront([1 2 2; 2 1 2], "
                "[3 3 3]); x = info.hypervolume;", "x")[0, 0])
assert abs(hv2 - 3) < 1e-12
# Point beyond ref contributes nothing but stays on the front.
src3 = "[idx, info] = paretofront([1 4; 6 0], [5 5]); "
assert abs(float(val(src3 + "x = info.hypervolume;", "x")[0, 0])
           - 4) < 1e-12
expect_error("idx = paretofront([1; 2; 3]);")
expect_error("idx = paretofront([1 4; 2 2], [5 5 5]);")
print("phase 324 paretofront: all tests passed")
