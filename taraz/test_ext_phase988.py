#!/usr/bin/env python3
"""Phase 988 tests: startuptime.  Real cold subprocess;
budget verdicts forced with generous/impossible budgets."""
import mr
from mr import run_source, EvalError


def run(src):
    env = run_source(src).env
    return bool(env["ok"][0, 0]), env["info"].data[0][0]


def field(info, name):
    return float(info[name][0, 0].real)


def cells(info, name):
    return [row[0] for row in info[name].data]


def expect_error(src):
    try:
        run_source(src)
    except EvalError:
        return
    raise AssertionError(f"expected EvalError: {src}")


ok, info = run("[ok, info] = startuptime(2, 60);")
assert ok
assert field(info, "nRepeats") == 2
assert field(info, "budgetSec") == 60
times = [float(v) for v in info["timesSec"][0]]
assert len(times) == 2
assert all(0 < t < 60 for t in times)
assert field(info, "minSec") == min(times)
assert field(info, "maxSec") == max(times)
assert abs(field(info, "meanSec") - sum(times) / 2) < 1e-12
assert min(times) <= field(info, "medianSec") <= max(times)
assert 0 < field(info, "scriptMedianSec") < 5
assert cells(info, "version") == [mr.VERSION]
# Impossible budget: median cold start cannot be 1 ms.
ok, info = run("[ok, info] = startuptime(1, 0.001);")
assert not ok
assert field(info, "medianSec") > 0.001
expect_error("[ok, info] = startuptime(0);")
expect_error("[ok, info] = startuptime(6);")
expect_error("[ok, info] = startuptime(1.5);")
expect_error("[ok, info] = startuptime(1, 0);")
expect_error("[ok, info] = startuptime(1, 10, 3);")
print("phase 988 startuptime: all tests passed")
