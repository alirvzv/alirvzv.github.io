#!/usr/bin/env python3
"""Phase 981 tests: orscriptsuite. Known textbook answers;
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


ok, info = run("[ok, info] = orscriptsuite();")
assert ok
assert field(info, "nCases") == 8
assert field(info, "nPass") == 8
assert field(info, "nFail") == 0
assert field(info, "passRate") == 100
assert field(info, "maxAbsErr") < 1e-9
assert field(info, "tol") == 1e-6
assert field(info, "elapsedSec") >= 0
assert cells(info, "caseNames") == ['lp-objective', 'lp-vertex', 'knapsack', 'shortest-path', 'max-flow', 'mst', 'assignment', 'mm1-queue']
assert [float(v) for v in info["caseOk"][0]] == [1.0] * 8
assert all(float(v) < 1e-9 for v in info["caseErr"][0])
# Hand answers inside the report: LP objective -36, vertex
# (2, 6), M/M/1 row [0.8 4 3.2 0.5 0.4].
expected = [row[0] for row in info["caseExpected"].data]
actual = [row[0] for row in info["caseActual"].data]
assert float(expected[0][0, 0]) == -36
assert [float(v) for v in actual[1][0]] == [2.0, 6.0]
assert [float(v) for v in expected[7][0]] == [0.8, 4.0, 3.2, 0.5, 0.4]
assert abs(float(actual[7][0][1]) - 4.0) < 1e-12

# A stricter tolerance still passes: answers are exact.
ok, info = run("[ok, info] = orscriptsuite(1e-12);")
assert ok and field(info, "tol") == 1e-12
expect_error("[ok, info] = orscriptsuite(0);")
expect_error("[ok, info] = orscriptsuite(2);")
expect_error("[ok, info] = orscriptsuite('x');")
expect_error("[ok, info] = orscriptsuite(1, 2);")
print("phase 981 orscriptsuite: all tests passed")
