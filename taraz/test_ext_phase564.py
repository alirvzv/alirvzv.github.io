#!/usr/bin/env python3
"""Phase 564 tests: crp2. Hand-computed load profiles."""
import numpy as np

from mr import run_source, EvalError


def val(src, var):
    return run_source(src).env[var]


def expect_error(src):
    try:
        run_source(src)
    except EvalError:
        return
    raise AssertionError(f"expected EvalError: {src}")

# 100 units due period 3, 0.1 h/unit + 5 h setup = 15 h load in
# period 3 against capacity 10: overload 5, leveled by moving 5 h
# into period 2's spare capacity.
src = "[load, leveled, info] = crp2([0 0 100], 0.1, [10 10 10], 'Setup', 5); "
assert np.allclose(val(src + "x = load;", "x").ravel(), [0, 0, 15])
assert np.allclose(val(src + "x = leveled;", "x").ravel(), [0, 5, 10])
assert np.allclose(val(src + "x = info.overload;", "x").ravel(), [0, 0, 5])
assert abs(float(val(src + "x = info.movedHours;", "x")[0, 0]) - 5) < 1e-9
assert bool(val(src + "x = info.feasible;", "x")[0, 0]) is True
assert abs(float(val(src + "x = info.peakUtilization;", "x")[0, 0]) - 1.5) < 1e-9
assert float(val(src + "x = info.bottleneckPeriod;", "x")[0, 0]) == 3

# Back-scheduling: item visits centre 1 then centre 2; OpLead of the
# second operation is 2 periods, so centre 1's load for an order due
# period 5 lands in period 3, centre 2's in period 5.
src = ("[load, leveled, info] = crp2([0 0 0 0 50], [0.2 0.1], "
       "[100 100 100 100 100; 100 100 100 100 100], "
       "'Sequence', [1 2], 'OpLead', [1 2]); ")
assert np.allclose(val(src + "x = load(1,:);", "x").ravel(),
                   [0, 0, 10, 0, 0])
assert np.allclose(val(src + "x = load(2,:);", "x").ravel(),
                   [0, 0, 0, 0, 5])

# Efficiency/utilization inflate load: 80 h of work at eff 0.8 and
# utilization 0.5 needs 80/(0.4) = 200 rated hours.
src = ("[load, leveled] = crp2(80, 1, 1000, 'Efficiency', 0.8, "
       "'Utilization', 0.5); ")
assert np.allclose(val(src + "x = load;", "x").ravel(), [200])

# Unabsorbable overload stays residual and infeasible: capacity
# [0 10], load 15 in period 2, nowhere earlier to go.
src = "[load, leveled, info] = crp2([0 150], 0.1, [0 10]); "
assert np.allclose(val(src + "x = info.residualOverload;", "x").ravel(),
                   [0, 5])
assert bool(val(src + "x = info.feasible;", "x")[0, 0]) is False

# MaxShift 0 forbids leveling entirely.
src = ("[load, leveled, info] = crp2([0 0 100], 0.1, [10 10 10], "
       "'Setup', 5, 'MaxShift', 0); ")
assert np.allclose(val(src + "x = leveled;", "x").ravel(), [0, 0, 15])
assert abs(float(val(src + "x = info.movedHours;", "x")[0, 0])) < 1e-9

# Pre-horizon load: order due period 2, later operation lead 3 ->
# first operation would fall before period 1; clamped and reported.
src = ("[load, leveled, info] = crp2([0 10 0], [1 1], "
       "[100 100 100; 100 100 100], 'Sequence', [1 2], "
       "'OpLead', [0 3]); ")
assert np.allclose(val(src + "x = load(1,:);", "x").ravel(), [10, 0, 0])
assert np.allclose(val(src + "x = info.preHorizonLoad;", "x").ravel(),
                   [10, 0])

expect_error("[l, v] = crp2([1 2], [0.1 0.2], [10 10]);")  # capacity shape
expect_error("[l, v] = crp2(10, 0.1, 10, 'Efficiency', 1.5);")
expect_error("[l, v] = crp2(10, [0.1 0.2], [10; 10], 'Sequence', [1 1]);")
expect_error("[l, v] = crp2(-1, 0.1, 10);")
print("phase 564 crp2: all tests passed")
