#!/usr/bin/env python3
"""Phase 450 tests: trafficsim. Hand-computed NaSch steps."""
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

# L=10, cars at 1 and 4, vmax=2, p=0. Speeds: step1 (1,1) -> 2,5;
# step2 (2,2) -> 4,7; step3 gaps 2 and 6, speeds (2,2) -> 6,9.
src = "[pos, info] = trafficsim(10, [1 4], 2, 0, 3); "
assert list(val(src + "x = pos;", "x").ravel()) == [6, 9]
assert list(val(src + "x = info.finalSpeeds;", "x").ravel()) == [2, 2]
assert num(src + "x = info.totalDistance;") == 10
assert abs(num(src + "x = info.meanSpeed;") - 10 / 6) < 1e-12
assert abs(num(src + "x = info.density;") - 0.2) < 1e-12
assert abs(num(src + "x = info.flow;") - 0.2 * 10 / 6) < 1e-12
assert num(src + "x = info.jamFraction;") == 0
assert list(val(src + "x = info.trajectory(:,1);", "x").ravel()) \
    == [1, 2, 4, 6]
# Full ring: every gap is 0, nothing ever moves.
srcj = "[pos, info] = trafficsim(4, [1 2 3 4], 3, 0, 5); "
assert list(val(srcj + "x = pos;", "x").ravel()) == [1, 2, 3, 4]
assert num(srcj + "x = info.jamFraction;") == 1
assert num(srcj + "x = info.flow;") == 0
# One free car: speeds 1,2,3,3 over 4 steps, ends at cell 10.
srcf = "[pos, info] = trafficsim(100, 1, 3, 0, 4); "
assert list(val(srcf + "x = pos;", "x").ravel()) == [10]
assert num(srcf + "x = info.totalDistance;") == 9
# pSlow = 1: acceleration is always undone, cars never move.
srcp = "[pos, info] = trafficsim(20, [3 10], 5, 1, 6, 2); "
assert list(val(srcp + "x = pos;", "x").ravel()) == [3, 10]
assert num(srcp + "x = info.totalDistance;") == 0
# Even placement by count: 5 cars on 10 cells start at 1,3,5,7,9;
# with vmax 1 and p 0 each step all move one cell (gap is 1).
srce = "[pos, info] = trafficsim(10, 5, 1, 0, 1); "
assert list(val(srce + "x = pos;", "x").ravel()) == [2, 4, 6, 8, 10]
expect_error("[pos, info] = trafficsim(10, [1 1], 2, 0, 3);")
expect_error("[pos, info] = trafficsim(10, [1 4], 2, 1.5, 3);")
expect_error("[pos, info] = trafficsim(10, 11, 2, 0, 3);")
print("phase 450 trafficsim: all tests passed")
