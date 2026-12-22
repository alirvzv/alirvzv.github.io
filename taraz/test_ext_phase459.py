#!/usr/bin/env python3
"""Phase 459 tests: servicesim. Hand-computed priority network."""
from mr import run_source, EvalError


def expect_error(src):
    try:
        run_source(src)
    except EvalError:
        return
    raise AssertionError(f"expected EvalError: {src}")

# Two stations, both classes route 1->2. Service class1 [2 3],
# class2 [4 1]. Jobs at 0: job1 class2, job2 class1.
# Station 1: class1 job2 first 0-2, then job1 2-6.
# Station 2: job2 2-5, job1 6-7. Departures job1 7, job2 5;
# waits job1 2, job2 0. Utilisations 6/7 and 4/7, bottleneck 1.
src = ("[tr, info] = servicesim([0 0], [2 1], [1 2; 1 2], "
       "[2 3; 4 1], [1 1]); x = [info.stationUtilization "
       "info.meanFlowByClass info.meanWaitByClass info.bottleneck "
       "info.makespan];")
r = run_source(src)
assert list(r.env["tr"][:, 2]) == [7, 5]           # departures
assert list(r.env["tr"][:, 4]) == [2, 0]           # total waits
x = r.env["x"].ravel()
assert abs(x[0] - 6 / 7) < 1e-12 and abs(x[1] - 4 / 7) < 1e-12
assert list(x[2:4]) == [5, 7]                      # flow by class
assert list(x[4:6]) == [0, 2]                      # wait by class
assert list(x[6:8]) == [1, 7]
# Different routes: class1 visits station 1 only, class2 visits
# station 2 then 1. Service [3 9; 2 4], one server each, jobs at 0.
# Job1 (class1): station1 0-3. Job2 (class2): station2 0-4, then
# station1 4-6. Departures 3 and 6, no waiting.
src2 = ("[tr, info] = servicesim([0 0], [1 2], [1 0; 2 1], "
        "[3 9; 2 4], [1 1]); x = info.meanFlowTime;")
r2 = run_source(src2)
assert list(r2.env["tr"][:, 2]) == [3, 6]
assert list(r2.env["tr"][:, 4]) == [0, 0]
assert float(r2.env["x"][0, 0]) == 4.5
expect_error("[tr, info] = servicesim([0], [3], [1; 1], [2; 2], 1);")
expect_error("[tr, info] = servicesim([0], [1], [0], [2], 1);")
expect_error("[tr, info] = servicesim([0], [1], [1], [0], 1);")
print("phase 459 servicesim: all tests passed")
