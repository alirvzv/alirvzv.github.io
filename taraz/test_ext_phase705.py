#!/usr/bin/env python3
"""Phase 705 tests: slam. Noise-free geometry, exact answers."""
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

# Robot drives +x twice; landmark straight ahead at (5,0) is seen at
# range 4 after step 1 (pose x=1) and range 3 after step 2 (x=2).
src = ("odom = [1 0 0; 1 0 0]; obs = [1 1 4 0; 2 1 3 0]; "
       "[pose, map, info] = slam(odom, obs); ")
assert abs(num(src + "x = pose(1);") - 2) < 1e-6
assert abs(num(src + "x = pose(2);")) < 1e-6
assert abs(num(src + "x = map(1, 2);") - 5) < 0.01
assert abs(num(src + "x = map(1, 3);")) < 0.01
assert num(src + "x = info.landmarkCount;") == 1
assert num(src + "x = size(info.trajectory, 1);") == 3
# Turn 90 degrees, then drive: landmark at (0,5) ahead after the
# turn (range 5, bearing 0), range 4 after driving to (0,1).
src2 = ("odom = [0 0 pi/2; 1 0 0]; obs = [1 1 5 0; 2 1 4 0]; "
        "[pose, map] = slam(odom, obs); ")
assert abs(num(src2 + "x = pose(1);")) < 1e-6
assert abs(num(src2 + "x = pose(2);") - 1) < 1e-6
assert abs(num(src2 + "x = map(1, 2);")) < 0.01
assert abs(num(src2 + "x = map(1, 3);") - 5) < 0.01
expect_error("slam([1 0], [1 1 4 0]);")
expect_error("slam([1 0 0], [2 1 4 0]);")
expect_error("slam([1 0 0], [1 1 -4 0]);")
print("phase 705 slam: all tests passed")
