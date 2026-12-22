#!/usr/bin/env python3
"""Phase 895 tests: pipelineproc.  Hand-computed finish matrix
for stages [2 3 1]."""
from mr import run_source, EvalError


def run(src):
    env = run_source(src).env
    return env["makespan"], env["info"].data[0][0]


def row(info, name):
    return [float(v) for v in info[name][0]]


def expect_error(src):
    try:
        run_source(src)
    except EvalError:
        return
    raise AssertionError(f"expected EvalError: {src}")

# Stages [2 3 1], 4 items, finish matrix by hand:
# item1: 2 5 6; item2: 4 8 9; item3: 6 11 12; item4: 8 14 15.
makespan, info = run("[makespan, info] = pipelineproc([2 3 1], 4);")
assert float(makespan[0, 0]) == 15
finish = [[float(v) for v in r] for r in info["finishTimes"]]
assert finish == [[2, 5, 6], [4, 8, 9], [6, 11, 12], [8, 14, 15]]
assert float(info["bottleneck"][0, 0]) == 2
assert float(info["latency"][0, 0]) == 6
assert abs(float(info["throughput"][0, 0]) - 4 / 15) < 1e-12
assert abs(float(info["speedup"][0, 0]) - 24 / 15) < 1e-12
util = row(info, "stageUtilization")
assert abs(util[0] - 8 / 15) < 1e-12
assert abs(util[1] - 12 / 15) < 1e-12
assert abs(util[2] - 4 / 15) < 1e-12
assert row(info, "stageIdle") == [7, 3, 11]
# Closed form check: latency + (n-1) * bottleneck = 6 + 3*3.
assert float(makespan[0, 0]) == 6 + 3 * 3
# One item: makespan is the latency, no overlap gain.
makespan, info = run("[makespan, info] = pipelineproc([2 3 1], 1);")
assert float(makespan[0, 0]) == 6
assert abs(float(info["speedup"][0, 0]) - 1) < 1e-12
# Equal stages: perfect pipeline, speedup -> stages as n grows;
# n=10, stage 1 x3: makespan 3 + 9 = 12, serial 30.
makespan, info = run("[makespan, info] = pipelineproc([1 1 1], 10);")
assert float(makespan[0, 0]) == 12
assert abs(float(info["speedup"][0, 0]) - 2.5) < 1e-12
expect_error("[makespan, info] = pipelineproc([2 0 1], 4);")
expect_error("[makespan, info] = pipelineproc([2 3], 0);")
expect_error("[makespan, info] = pipelineproc([], 4);")
print("phase 895 pipelineproc: all tests passed")
