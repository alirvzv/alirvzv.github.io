#!/usr/bin/env python3
"""Phase 456 tests: airportsim. Hand-computed runway/gate schedules."""
from mr import run_source, EvalError


def expect_error(src):
    try:
        run_source(src)
    except EvalError:
        return
    raise AssertionError(f"expected EvalError: {src}")

# 1 runway, 1 gate, land 2, gate 10, takeoff 2, two flights at 0.
# Flight 1: land 0-2, gate 2-12, takeoff 12-14.
# Flight 2: land 2-4, gate wait 4-12, gate 12-22, takeoff 22-24.
# Delays vs ideal 14: 0 and 10.
src = ("[tr, info] = airportsim([0 0], [10 10], 1, 1, 2, 2); "
       "x = [info.runwayUtilization info.gateUtilization "
       "info.meanDelay info.meanGateWait info.makespan];")
r = run_source(src)
assert list(r.env["tr"][:, 6]) == [14, 24]         # departures
assert list(r.env["tr"][:, 7]) == [0, 10]          # delays
assert list(r.env["tr"][:, 3]) == [2, 12]          # gate starts
x = r.env["x"].ravel()
assert abs(x[0] - 8 / 24) < 1e-12 and abs(x[1] - 20 / 24) < 1e-12
assert list(x[2:]) == [5, 4, 24]                   # gate waits 0 and 8
# Departure wins a runway tie: flight 2 arrives at 12 exactly when
# flight 1 is ready to take off; flight 1 leaves 12-14 first, then
# flight 2 lands 14-16, gate 16-26, takeoff 26-28 (2 gates).
src2 = ("[tr, info] = airportsim([0 12], [10 10], 1, 2, 2, 2); "
        "x = info.maxDelay;")
r2 = run_source(src2)
assert list(r2.env["tr"][:, 1]) == [0, 14]         # landing starts
assert list(r2.env["tr"][:, 6]) == [14, 28]
assert float(r2.env["x"][0, 0]) == 2               # ideal 26, actual 28
expect_error("[tr, info] = airportsim([0 0], [10], 1, 1);")
expect_error("[tr, info] = airportsim([0], [10], 0, 1);")
expect_error("[tr, info] = airportsim([0], [-10], 1, 1);")
print("phase 456 airportsim: all tests passed")
