#!/usr/bin/env python3
"""Phase 983 tests: ctrlscriptsuite. Known textbook answers;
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


ok, info = run("[ok, info] = ctrlscriptsuite();")
assert ok
assert field(info, "nCases") == 9
assert field(info, "nPass") == 9
assert field(info, "nFail") == 0
assert field(info, "passRate") == 100
assert field(info, "maxAbsErr") < 1e-9
assert field(info, "tol") == 1e-6
assert field(info, "elapsedSec") >= 0
assert cells(info, "caseNames") == ['step-final', 'step-steady', 'dc-gain', 'damping-wn', 'damping-zeta', 'impulse-final', 'poles', 'bode-w1', 'controllability']
assert [float(v) for v in info["caseOk"][0]] == [1.0] * 9
assert all(float(v) < 1e-9 for v in info["caseErr"][0])
import math
expected = [row[0] for row in info["caseExpected"].data]
assert abs(float(expected[0][0, 0]) - (1 - math.exp(-5))) < 1e-15
assert abs(float(expected[2][0, 0]) - 2 / 3) < 1e-15
assert [float(v) for v in expected[6][0]] == [-2.0, -1.0]
assert abs(float(expected[7][0][0]) - 1 / math.sqrt(2)) < 1e-15
assert float(expected[7][0][1]) == -45

# A stricter tolerance still passes: answers are exact.
ok, info = run("[ok, info] = ctrlscriptsuite(1e-12);")
assert ok and field(info, "tol") == 1e-12
expect_error("[ok, info] = ctrlscriptsuite(0);")
expect_error("[ok, info] = ctrlscriptsuite(2);")
expect_error("[ok, info] = ctrlscriptsuite('x');")
expect_error("[ok, info] = ctrlscriptsuite(1, 2);")
print("phase 983 ctrlscriptsuite: all tests passed")
