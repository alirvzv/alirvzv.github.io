#!/usr/bin/env python3
"""Phase 455 tests: ports_sim. Hand-computed berthing schedules."""
from mr import run_source, EvalError


def expect_error(src):
    try:
        run_source(src)
    except EvalError:
        return
    raise AssertionError(f"expected EvalError: {src}")

# 2 berths, 2 cranes, 1 crane per ship, 100 boxes at rate 10:
# ships 1-2 unload 0-10, ship 3 waits, unloads 10-20.
src = ("[tr, info] = ports_sim([0 0 0], [100 100 100], 2, 2, 10); "
       "x = [info.berthUtilization info.craneUtilization "
       "info.meanWait info.meanTurnaround info.makespan];")
r = run_source(src)
assert list(r.env["tr"][:, 1]) == [0, 0, 10]       # berthing starts
assert list(r.env["tr"][:, 2]) == [10, 10, 20]     # departures
assert list(r.env["x"].ravel()) == [0.75, 0.75, 10 / 3, 40 / 3, 20]
# Head-of-line blocking: 2 berths, 3 cranes, cranes per ship [2 2 1].
# Ship 1 takes 2 cranes 0-5 (100 boxes, 2 cranes, rate 10); ship 2
# (needs 2) blocks ship 3 (needs 1, and 1 crane is free) until 5.
# Then ship 2 unloads 5-10 and ship 3 (10 boxes) 5-6.
src2 = ("[tr, info] = ports_sim([0 0 0], [100 100 10], 2, 3, 10, "
        "[2 2 1]); x = info.maxWait;")
r2 = run_source(src2)
assert list(r2.env["tr"][:, 1]) == [0, 5, 5]
assert list(r2.env["tr"][:, 2]) == [5, 10, 6]
assert float(r2.env["x"][0, 0]) == 5
# More cranes per ship unload faster: 200 boxes, 4 cranes, rate 10
# takes 5 time units.
src3 = "[tr, info] = ports_sim(3, 200, 1, 4, 10, 4); x = info.makespan;"
r3 = run_source(src3)
assert float(r3.env["x"][0, 0]) == 8
assert list(r3.env["tr"][:, 3]) == [0]
expect_error("[tr, info] = ports_sim([0 0], [100], 2, 2, 10);")
expect_error("[tr, info] = ports_sim([0], [100], 2, 2, 10, 3);")
expect_error("[tr, info] = ports_sim([0], [100], 0, 2, 10);")
print("phase 455 ports_sim: all tests passed")
