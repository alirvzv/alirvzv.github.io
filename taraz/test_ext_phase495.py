#!/usr/bin/env python3
"""Phase 495 tests: milk_run. Hand-computed routes."""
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

# Help example: stops (3,0),(4,0) share a vehicle (load 4 = cap),
# tour 3+1+4 = 8; stop (0,4) alone, tour 8.  Cost 2*100 + 16 = 216.
src = "[cost, info] = milk_run([0 0; 3 0; 4 0; 0 4], [2 2 2], 4, 100, 1); "
assert abs(num(src + "x = cost;") - 216) < 1e-9
assert num(src + "x = info.nVehicles;") == 2
assert abs(num(src + "x = info.totalDistance;") - 16) < 1e-9
routes = val(src + "x = info.routes;", "x")
served = sorted(int(v) for row in routes for v in row if v > 0)
assert served == [2, 3, 4]
loads = val(src + "x = info.routeLoads;", "x").ravel()
assert all(load <= 4 + 1e-12 for load in loads)
assert abs(loads.sum() - 6) < 1e-12
# One stop at distance 5 (3-4-5 triangle): tour 10, cost 50 + 2*10.
src = "[cost, info] = milk_run([0 0; 3 4], [1], 10, 50, 2); "
assert abs(num(src + "x = cost;") - 70) < 1e-12
assert num(src + "x = info.nVehicles;") == 1
# Capacity forcing singletons: three stops demand 3, cap 4, so no
# pair fits; three vehicles whatever the geometry.
src = ("[cost, info] = milk_run([0 0; 1 0; 2 0; 3 0], [3 3 3], "
       "4, 10, 1); ")
assert num(src + "x = info.nVehicles;") == 3
assert abs(num(src + "x = info.totalDistance;") - 12) < 1e-9
expect_error("[cost] = milk_run([0 0; 3 0], [5], 4, 100, 1);")
expect_error("[cost] = milk_run([0 0; 3 0], [1 1], 4, 100, 1);")
expect_error("[cost] = milk_run([0 0; 3 0], [1], 0, 100, 1);")
print("phase 495 milk_run: all tests passed")
