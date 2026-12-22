#!/usr/bin/env python3
"""Phase 888 tests: asyncfutures.  Hand-scheduled list scheduling
on two workers."""
from mr import run_source, EvalError


def run(src):
    env = run_source(src).env
    return env["order"], env["info"].data[0][0]


def row(info, name):
    return [float(v) for v in info[name][0]]


def expect_error(src):
    try:
        run_source(src)
    except EvalError:
        return
    raise AssertionError(f"expected EvalError: {src}")

# Durations [3 1 2 2], two workers, by hand:
# task1 W1 0-3, task2 W2 0-1, task3 W2 1-3, task4 W1 3-5
# (both free at 3, tie to W1).  Finishes 3,1,3,5.
order, info = run("[order, info] = asyncfutures([3 1 2 2], 2);")
assert [float(v) for v in order[0]] == [2, 1, 3, 4]
assert row(info, "start") == [0, 0, 1, 3]
assert row(info, "finish") == [3, 1, 3, 5]
assert row(info, "workerOf") == [1, 2, 2, 1]
assert float(info["makespan"][0, 0]) == 5
# Total work 8 over 2 workers x 5 time units.
assert abs(float(info["utilization"][0, 0]) - 0.8) < 1e-12
assert row(info, "busyPerWorker") == [5, 3]
assert row(info, "idlePerWorker") == [0, 2]
assert float(info["meanWait"][0, 0]) == 1
# One worker: strict submission order, makespan is the sum.
order, info = run("[order, info] = asyncfutures([2 5 1], 1);")
assert [float(v) for v in order[0]] == [1, 2, 3]
assert float(info["makespan"][0, 0]) == 8
assert row(info, "start") == [0, 2, 7]
# Workers >= tasks: everything starts at zero, shortest first.
order, info = run("[order, info] = asyncfutures([4 1 3], 5);")
assert [float(v) for v in order[0]] == [2, 3, 1]
assert row(info, "start") == [0, 0, 0]
assert float(info["makespan"][0, 0]) == 4
expect_error("[order, info] = asyncfutures([1 -2], 2);")
expect_error("[order, info] = asyncfutures([1 2], 0);")
expect_error("[order, info] = asyncfutures([1 0], 2);")
print("phase 888 asyncfutures: all tests passed")
