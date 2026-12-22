#!/usr/bin/env python3
"""Phase 446 tests: desim. Hand-computed expected values."""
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

# One resource, capacity 1. Job1 (entity1) 0-5; job2 (entity2) ready
# at 1, waits, runs 5-8 (wait 4); job3 (entity1) requested at 2 but
# entity1 is busy until 5, ready at 5, resource busy until 8, runs
# 8-10 (wait 3). Makespan 10, utilisation (5+3+2)/10 = 1.
src = "[tr, info] = desim([0 1 1 5; 1 2 1 3; 2 1 1 2], 1); "
assert list(val(src + "x = tr(:,5);", "x").ravel()) == [0, 5, 8]
assert list(val(src + "x = tr(:,6);", "x").ravel()) == [5, 8, 10]
assert list(val(src + "x = tr(:,7);", "x").ravel()) == [0, 4, 3]
assert list(val(src + "x = tr(:,4);", "x").ravel()) == [0, 1, 5]
assert num(src + "x = info.makespan;") == 10
assert abs(num(src + "x = info.meanWait;") - 7 / 3) < 1e-12
assert num(src + "x = info.maxWait;") == 4
assert num(src + "x = info.utilization(1);") == 1
assert num(src + "x = info.eventsProcessed;") == 6
assert abs(num(src + "x = info.throughput;") - 0.3) < 1e-12
# Capacity 2 on resource 1 plus a second resource: no waiting at all.
src2 = "[tr, info] = desim([0 1 1 4; 0 2 1 4; 1 3 2 2], [2 1]); "
assert list(val(src2 + "x = tr(:,7);", "x").ravel()) == [0, 0, 0]
assert num(src2 + "x = info.makespan;") == 4
assert num(src2 + "x = info.utilization(1);") == 1      # 8/(2*4)
assert num(src2 + "x = info.utilization(2);") == 0.5    # 2/(1*4)
# Departure before ready at the same instant: job2 ready at 5 exactly
# when job1 ends, and queued job3 (ready at 1) takes the unit first.
src3 = "[tr, info] = desim([0 1 1 5; 5 2 1 1; 1 3 1 2], 1); "
assert list(val(src3 + "x = tr(:,5);", "x").ravel()) == [0, 7, 5]
assert num(src3 + "x = info.maxQueue(1);") == 1
expect_error("[tr, info] = desim([0 1 3 5], [1 1]);")   # no resource 3
expect_error("[tr, info] = desim([0 1 1 -5], 1);")      # negative duration
expect_error("[tr, info] = desim([0 1 1], 1);")         # three columns
print("phase 446 desim: all tests passed")
