#!/usr/bin/env python3
"""Phase 552 tests: linebalance2. Hand-computed expected values."""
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

# Tasks [5 3 4 2 6], chain 1->{2,3}->4->5, cycle 10, tasks 3,4
# zoned together (6 min).  RPW order 1,2,(3,4),5 gives stations
# [1 1 2 2 3], loads [8 6 6], efficiency 20/30, smoothness
# sqrt(0+4+4) = 2.828, theoretical min ceil(20/10) = 2.
src = ("P = [0 1 1 0 0; 0 0 0 1 0; 0 0 0 1 0; 0 0 0 0 1; "
       "0 0 0 0 0]; [assign, info] = linebalance2([5 3 4 2 6], "
       "P, 10, [0 0 1 1 0]); ")
a = val(src + "x = assign;", "x")
assert [float(v) for v in a[0]] == [1, 1, 2, 2, 3]
assert num(src + "x = info.stations;") == 3
loads = val(src + "x = info.stationLoads;", "x")
assert [float(v) for v in loads[0]] == [8, 6, 6]
assert abs(num(src + "x = info.efficiency;") - 20/30) < 1e-12
assert abs(num(src + "x = info.smoothnessIndex;") - 8**0.5) < 1e-12
assert num(src + "x = info.theoreticalMinStations;") == 2
# Precedence respected: station of each predecessor <= successor.
assert float(a[0, 0]) <= float(a[0, 3]) <= float(a[0, 4])
expect_error("[a, i] = linebalance2([5 3], [0 1; 1 0], 10);")
expect_error("[a, i] = linebalance2([11 3], [0 1; 0 0], 10);")
expect_error("[a, i] = linebalance2([6 6], [0 0; 0 0], 10, [1 1]);")
print("phase 552 linebalance2: all tests passed")
