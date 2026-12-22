#!/usr/bin/env python3
"""Phase 982 tests: statscriptsuite. Known textbook answers;
report contents checked against hand values."""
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


ok, info = run("[ok, info] = statscriptsuite();")
assert ok
assert field(info, "nCases") == 10
assert field(info, "nPass") == 10
assert field(info, "nFail") == 0
assert field(info, "passRate") == 100
assert field(info, "maxAbsErr") < 1e-9
assert field(info, "tol") == 1e-6
assert field(info, "elapsedSec") >= 0
assert cells(info, "caseNames") == ['mean', 'variance', 'std', 'normcdf', 'norminv', 'binocdf', 'poisscdf', 'correlation', 'quantile-median', 'regression']
assert [float(v) for v in info["caseOk"][0]] == [1.0] * 10
assert all(float(v) < 1e-9 for v in info["caseErr"][0])
import math
expected = [row[0] for row in info["caseExpected"].data]
assert float(expected[0][0, 0]) == 5
assert abs(float(expected[1][0, 0]) - 32 / 7) < 1e-15
assert abs(float(expected[5][0, 0]) - 638 / 1024) < 1e-15
assert abs(float(expected[6][0, 0]) - 8.5 * math.exp(-3)) < 1e-15
assert [float(v) for v in expected[9][0]] == [1.0, 2.0]

# A stricter tolerance still passes: answers are exact.
ok, info = run("[ok, info] = statscriptsuite(1e-12);")
assert ok and field(info, "tol") == 1e-12
expect_error("[ok, info] = statscriptsuite(0);")
expect_error("[ok, info] = statscriptsuite(2);")
expect_error("[ok, info] = statscriptsuite('x');")
expect_error("[ok, info] = statscriptsuite(1, 2);")
print("phase 982 statscriptsuite: all tests passed")
