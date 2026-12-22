#!/usr/bin/env python3
"""Phase 546 tests: leanflow. Hand-computed expected values."""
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

# takt = 450/480 = 0.9375; work 2.4 -> ceil(2.4/0.9375)=3 operators;
# bottleneck 0.9 -> capacity 450/0.9 = 500/day; efficiency
# 2.4/(3*0.9375) = 0.85333; Little: 100/(480/450) = 93.75 min.
src = "[takt, info] = leanflow(480, 450, [0.8 0.9 0.7], 100); "
assert abs(num(src + "x = takt;") - 0.9375) < 1e-12
assert num(src + "x = info.operatorsNeeded;") == 3
assert num(src + "x = info.bottleneckIndex;") == 2
assert abs(num(src + "x = info.capacityPerDay;") - 500) < 1e-9
assert abs(num(src + "x = info.balanceEfficiency;") - 2.4/2.8125) < 1e-12
assert abs(num(src + "x = info.flowTimeMin;") - 93.75) < 1e-9
assert bool(val(src + "x = info.meetsDemand;", "x")[0, 0]) is True
loads = val(src + "x = info.stationLoads;", "x")
assert abs(float(loads[0, 1]) - 0.96) < 1e-12
# Demand above bottleneck capacity: 600/day needs takt 0.75 < 0.9.
src2 = "[takt, info] = leanflow(600, 450, [0.8 0.9 0.7]); "
assert bool(val(src2 + "x = info.meetsDemand;", "x")[0, 0]) is False
expect_error("[t, i] = leanflow(0, 450, [0.8 0.9]);")
expect_error("[t, i] = leanflow(480, 450, [0.8 -0.9]);")
print("phase 546 leanflow: all tests passed")
