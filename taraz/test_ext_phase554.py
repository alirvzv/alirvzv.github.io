#!/usr/bin/env python3
"""Phase 554 tests: materialhandling. Hand-computed expected values."""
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

# Trips ceil(100/30)=4 and ceil(50/30)=2; loaded distance
# (4+2)*10 = 60, travel 120, cost 120*2 = 240, time 120/20 = 6,
# utilization 150/(6*30) = 0.8333.
src = ("[cost, info] = materialhandling([0 100; 50 0], "
       "[0 10; 10 0], 30, 2, 20); ")
assert num(src + "x = cost;") == 240
assert num(src + "x = info.totalTrips;") == 6
assert num(src + "x = info.loadedDistance;") == 60
assert num(src + "x = info.travelDistance;") == 120
assert num(src + "x = info.handlingTime;") == 6
assert abs(num(src + "x = info.avgLoadUtilization;") - 150/180) < 1e-12
trips = val(src + "x = info.trips;", "x")
assert float(trips[0, 1]) == 4 and float(trips[1, 0]) == 2
expect_error("[c, i] = materialhandling([0 100; 50 0], [0 0; 10 0], 30);")
expect_error("[c, i] = materialhandling([0 100], [0 10; 10 0], 30);")
print("phase 554 materialhandling: all tests passed")
