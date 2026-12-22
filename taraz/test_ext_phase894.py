#!/usr/bin/env python3
"""Phase 894 tests: workstealing.  Hand-simulated deque pops and
steals."""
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

# Chunks W1=[1 1 1 9], W2=[1 1 1 1].  W1 pops task4 (9) at once;
# W2 pops 8,7,6,5 finishing at t=4, then steals W1's oldest
# queued tasks 1,2,3 at t=4,5,6.  Makespan 9 = the long task.
makespan, info = run(
    "[makespan, info] = workstealing([1 1 1 9 1 1 1 1], 2);")
assert float(makespan[0, 0]) == 9
assert float(info["steals"][0, 0]) == 3
log = [[float(v) for v in r] for r in info["stealLog"]]
assert log == [[4, 2, 1, 1], [5, 2, 1, 2], [6, 2, 1, 3]]
assert row(info, "workerOf") == [2, 2, 2, 1, 2, 2, 2, 2]
assert row(info, "start") == [4, 5, 6, 0, 3, 2, 1, 0]
assert float(info["staticMakespan"][0, 0]) == 12
assert float(info["lowerBound"][0, 0]) == 9
assert abs(float(info["utilization"][0, 0]) - 16 / 18) < 1e-12
assert abs(float(info["speedupVsStatic"][0, 0]) - 12 / 9) < 1e-12
# Balanced work: nobody steals, makespan is the chunk sum.
makespan, info = run("[makespan, info] = workstealing([2 2 2 2], 2);")
assert float(makespan[0, 0]) == 4
assert float(info["steals"][0, 0]) == 0
assert info["stealLog"].shape == (0, 4)
assert abs(float(info["utilization"][0, 0]) - 1) < 1e-12
# One worker pops its deque LIFO: task order 3,2,1.
makespan, info = run("[makespan, info] = workstealing([1 2 3], 1);")
assert float(makespan[0, 0]) == 6
assert row(info, "start") == [5, 3, 0]
expect_error("[makespan, info] = workstealing([1 2], 3);")
expect_error("[makespan, info] = workstealing([1 -2], 2);")
expect_error("[makespan, info] = workstealing([1 2], 0);")
print("phase 894 workstealing: all tests passed")
