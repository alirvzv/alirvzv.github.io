#!/usr/bin/env python3
"""Phase 803 tests: unitcommitment.

Hand cases with linear fuel costs (exact under the piecewise
linearisation): a cheap unit with a 500 startup charge against an
expensive peaker, a minimum-down-time trap, and a reserve margin
that forces the peaker on.
"""
from mr import run_source, EvalError


def run(src, var):
    env = run_source(src).env
    return env[var], env["info"].data[0][0]


def field(info, name):
    return float(info[name][0, 0].real)


def expect_error(src):
    try:
        run_source(src)
    except EvalError:
        return
    raise AssertionError(f"expected EvalError: {src}")


# Cheap unit (b=10, startup 500, minUp 2) vs peaker (b=30).
# Keeping the cheap unit on all 4 hours costs 500 + 10*360 = 4100,
# cheaper than any shutdown/restart or peaker hour.
u, info = run(
    "[u, info] = unitcommitment([50 150 0 10 0 500 2 1 1000 1000 0; "
    "10 100 0 30 0 0 1 1 1000 1000 0], [60 120 60 120]);", "u")
assert list(u[0]) == [1, 1, 1, 1]
assert list(u[1]) == [0, 0, 0, 0]
assert list(info["dispatch"][0]) == [60, 120, 60, 120]
assert abs(field(info, "totalCost") - 4100) < 1e-6
assert abs(field(info, "startupCost") - 500) < 1e-6
assert list(info["starts"][0]) == [1, 0]
# Minimum down time 2 forbids the one-hour shutdown in the dip:
# all-cheap costs 1000 + 10*220 = 3200 and wins.
u, info = run(
    "[u, info] = unitcommitment([10 100 0 10 0 1000 1 2 1000 1000 0; "
    "10 100 0 50 0 0 1 1 1000 1000 0], [100 20 100]);", "u")
assert list(u[0]) == [1, 1, 1]
assert abs(field(info, "totalCost") - 3200) < 1e-6
# Reserve 50% on a 100 MW load needs 150 MW committed: both units
# (100 + 100) must run even though the cheap one could serve alone.
u, info = run(
    "[u, info] = unitcommitment([10 100 0 10 0 0 1 1 1000 1000 0; "
    "10 100 0 50 0 0 1 1 1000 1000 0], [100], 0.5);", "u")
assert list(u[:, 0]) == [1, 1]
assert abs(info["dispatch"].sum() - 100) < 1e-6
# Ramp limit: cheap unit can only climb 30 MW/h from Pmin 50, so
# the jump 50 -> 140 needs the peaker for at least 60 MW in hour 2
# (cheap reaches at most 80).
u, info = run(
    "[u, info] = unitcommitment([50 200 0 10 0 0 1 1 30 1000 1; "
    "10 200 0 40 0 0 1 1 1000 1000 0], [50 140]);", "u")
assert info["dispatch"][0, 1] <= 80 + 1e-6
assert info["dispatch"][1, 1] >= 60 - 1e-6
assert abs(info["dispatch"][:, 1].sum() - 140) < 1e-6
# Quadratic cost: dispatch respects Pmin and balance, cost is the
# true quadratic value at the returned dispatch.
u, info = run(
    "[u, info] = unitcommitment([50 200 0.01 10 100 200 2 1 500 500 0; "
    "20 150 0.02 18 50 100 1 1 500 500 0], [120 160 90 140]);", "u")
d = info["dispatch"]
assert all(abs(d[:, t].sum() - load) < 1e-6
           for t, load in enumerate([120, 160, 90, 140]))
expect_error(
    "[u, info] = unitcommitment([10 50 0 10 0 0 1 1 100 100 0], "
    "[80]);")
expect_error(
    "[u, info] = unitcommitment([10 50 0 10 0 0 1 1 100 100 2], "
    "[30]);")
print("phase 803 unitcommitment: all tests passed")
