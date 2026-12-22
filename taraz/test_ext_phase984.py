#!/usr/bin/env python3
"""Phase 984 tests: iescriptsuite. Known textbook answers;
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


ok, info = run("[ok, info] = iescriptsuite();")
assert ok
assert field(info, "nCases") == 8
assert field(info, "nPass") == 8
assert field(info, "nFail") == 0
assert field(info, "passRate") == 100
assert field(info, "maxAbsErr") < 1e-9
assert field(info, "tol") == 1e-6
assert field(info, "elapsedSec") >= 0
assert cells(info, "caseNames") == ['eoq', 'epq', 'reorder-point', 'oee', 'takt', 'break-even', 'newsvendor', 'little-law']
assert [float(v) for v in info["caseOk"][0]] == [1.0] * 8
assert all(float(v) < 1e-9 for v in info["caseErr"][0])
import math
expected = [row[0] for row in info["caseExpected"].data]
assert abs(float(expected[0][0, 0]) - math.sqrt(500000)) < 1e-12
assert abs(float(expected[2][0, 0])
           - (100 + 1.65 * 4 * math.sqrt(5))) < 1e-12
assert abs(float(expected[3][0, 0])
           - 0.875 * (380 / 420) * 0.95) < 1e-15
assert float(expected[4][0, 0]) == 5
assert float(expected[5][0, 0]) == 500

# A stricter tolerance still passes: answers are exact.
ok, info = run("[ok, info] = iescriptsuite(1e-12);")
assert ok and field(info, "tol") == 1e-12
expect_error("[ok, info] = iescriptsuite(0);")
expect_error("[ok, info] = iescriptsuite(2);")
expect_error("[ok, info] = iescriptsuite('x');")
expect_error("[ok, info] = iescriptsuite(1, 2);")
print("phase 984 iescriptsuite: all tests passed")
