#!/usr/bin/env python3
"""Phase 458 tests: productionsim. Hand-computed blocking schedules."""
from mr import run_source, EvalError


def expect_error(src):
    try:
        run_source(src)
    except EvalError:
        return
    raise AssertionError(f"expected EvalError: {src}")

# Machines [2 5], buffer 0, 3 jobs. Job1: m1 0-2, m2 2-7.
# Job2: m1 2-4, blocked 4-7, m2 7-12. Job3: m1 7-9, blocked 9-12,
# m2 12-17. Blocked time on m1 = 3+3 = 6.
src = ("[done, info] = productionsim(3, [2 5], 0); "
       "x = [info.makespan info.blockedTime info.utilization "
       "info.meanFlowTime];")
r = run_source(src)
assert list(r.env["done"].ravel()) == [7, 12, 17]
x = r.env["x"].ravel()
assert x[0] == 17 and list(x[1:3]) == [6, 0]
assert abs(x[3] - 6 / 17) < 1e-12 and abs(x[4] - 15 / 17) < 1e-12
assert x[5] == 12                       # (7+12+17)/3
# Buffer 1: job2 waits in the buffer 4-7 instead of blocking m1, so
# job3 runs on m1 4-6 and blocks only 6-7. Same makespan, blocked 1.
src2 = ("[done, info] = productionsim(3, [2 5], 1); "
        "x = [info.makespan info.blockedTime(1) info.maxBuffer(1)];")
r2 = run_source(src2)
assert list(r2.env["done"].ravel()) == [7, 12, 17]
assert list(r2.env["x"].ravel()) == [17, 1, 1]
# Balanced line, big buffer: no blocking, bottleneck sets the pace.
# Machines [3 3], 4 jobs: completions 6, 9, 12, 15.
src3 = ("[done, info] = productionsim(4, [3 3], 10); "
        "x = [info.blockedTime info.utilization];")
r3 = run_source(src3)
assert list(r3.env["done"].ravel()) == [6, 9, 12, 15]
assert list(r3.env["x"].ravel()) == [0, 0, 12 / 15, 12 / 15]
# Three machines, zero buffers, proc [1 4 1], 2 jobs:
# job1: 0-1, 1-5, 5-6. job2: m1 1-2, blocked 2-5, m2 5-9, m3 9-10.
src4 = ("[done, info] = productionsim(2, [1 4 1], 0); "
        "x = info.blockedTime;")
r4 = run_source(src4)
assert list(r4.env["done"].ravel()) == [6, 10]
assert list(r4.env["x"].ravel()) == [3, 0, 0]
expect_error("[done, info] = productionsim(3, [2 5], -1);")
expect_error("[done, info] = productionsim(0, [2 5], 0);")
expect_error("[done, info] = productionsim(3, [2 -5], 0);")
print("phase 458 productionsim: all tests passed")
