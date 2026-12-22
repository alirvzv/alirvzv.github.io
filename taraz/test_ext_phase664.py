#!/usr/bin/env python3
"""Phase 664 tests: roadroute. Hand-solved small road graph."""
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


EDGES = "[1 2 10 50; 2 4 10 50; 1 3 15 90; 3 4 15 90; 2 3 5 30]"
# Fastest: 1-3-4 = 30 km at 90 km/h = 20 min.  Second: 1-2-4 = 24 min.
src = f"[path, info] = roadroute({EDGES}, 1, 4, 'K', 2); "
assert val(src, "path").tolist() == [[1.0, 3.0, 4.0]]
assert abs(num(src + "x = info.timeMin;") - 20) < 1e-9
assert abs(num(src + "x = info.distanceKm;") - 30) < 1e-9
alt_t = val(src + "x = info.altTimesMin;", "x")
assert alt_t.shape == (1, 2)
assert abs(alt_t[0, 0] - 20) < 1e-9 and abs(alt_t[0, 1] - 24) < 1e-9
alt2 = val(src + "x = info.altPaths{2};", "x")
assert alt2.tolist() == [[1.0, 2.0, 4.0]]
# Legs: two legs, cumulative distance ends at total distance.
legs = val(src + "x = info.legs;", "x")
assert legs.shape == (2, 6)
assert abs(legs[:, 2].sum() - 30) < 1e-9
assert abs(legs[-1, 5] - 30) < 1e-9
assert abs(legs[:, 4].sum() - 20) < 1e-9
# Shortest: 1-2-4 = 20 km, 24 min.
src = f"[path, info] = roadroute({EDGES}, 1, 4, 'Mode', 'shortest'); "
assert val(src, "path").tolist() == [[1.0, 2.0, 4.0]]
assert abs(num(src + "x = info.distanceKm;") - 20) < 1e-9
assert abs(num(src + "x = info.timeMin;") - 24) < 1e-9
# Closing edge 3 (1-3) forces the 1-2-4 route even when fastest.
src = f"[path, info] = roadroute({EDGES}, 1, 4, 'Avoid', 3); "
assert val(src, "path").tolist() == [[1.0, 2.0, 4.0]]
assert abs(num(src + "x = info.timeMin;") - 24) < 1e-9
# Default speed when the speed column is absent: 10 km at 50 = 12 min.
src = "[path, info] = roadroute([1 2 10; 2 3 10], 1, 3); "
assert abs(num(src + "x = info.timeMin;") - 24) < 1e-9
# Directed graph: 1->2->3 exists, 3->1 does not.
src = ("[path, info] = roadroute([1 2 5 50; 2 3 5 50; 1 3 20 50], "
       "1, 3, 'Directed', true); ")
assert val(src, "path").tolist() == [[1.0, 2.0, 3.0]]
expect_error("[path, info] = roadroute([1 2 5 50; 2 3 5 50], 3, 1, "
             "'Directed', true);")
# Undirected version of the same graph routes back.
src = "[path, info] = roadroute([1 2 5 50; 2 3 5 50], 3, 1); "
assert val(src, "path").tolist() == [[3.0, 2.0, 1.0]]
# A* with node coordinates finds the same optimum.
src = (f"[path, info] = roadroute({EDGES}, 1, 4, 'Nodes', "
       "[35 51; 35.1 51; 35.05 51.1; 35.2 51]); ")
assert val(src, "path").tolist() == [[1.0, 3.0, 4.0]]
assert val(src + "x = info.algorithm;", "x") == "A*"
# Source equals target: trivial path, zero cost.
src = f"[path, info] = roadroute({EDGES}, 2, 2); "
assert val(src, "path").tolist() == [[2.0]]
assert num(src + "x = info.distanceKm;") == 0
expect_error(f"[path, info] = roadroute({EDGES}, 1, 9);")
expect_error("[path, info] = roadroute([1 2 -5 50], 1, 2);")
expect_error(f"[path, info] = roadroute({EDGES}, 1, 4, 'Mode', 'cheap');")
expect_error("[path, info] = roadroute([1 2 5 50; 3 4 5 50], 1, 4);")
print("phase 664 roadroute: all tests passed")
