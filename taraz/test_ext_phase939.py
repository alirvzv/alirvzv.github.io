#!/usr/bin/env python3
"""Phase 939 tests: contractcheck.  Shrunk witnesses and the
vacuous case are hand-known."""
from mr import run_source, EvalError


def run(src):
    env = run_source(src).env
    return bool(env["ok"][0, 0]), env["info"].data[0][0]


def field(info, name):
    return float(info[name][0, 0].real)


def expect_error(src):
    try:
        run_source(src)
    except EvalError:
        return
    raise AssertionError(f"expected EvalError: {src}")


# sqrt contract holds on its precondition domain.
ok, info = run(
    "[ok, info] = contractcheck(@(x) sqrt(x(1)), "
    "@(x) x(1) >= 0, @(x, y) y >= 0 && "
    "abs(y^2 - x(1)) < 1e-9, 0, 100, 'Seed', 1);")
assert ok and field(info, "vacuous") == 0
assert field(info, "nChecked") == field(info, "nSampled")
assert field(info, "nSkippedPre") == 0
assert info["counterexample"].size == 0

# Precondition filters half the box: x >= 0 on [-10, 10] keeps
# the boundary points 10, 0, 0 and about half the samples.
ok, info = run(
    "[ok, info] = contractcheck(@(x) sqrt(x(1)), "
    "@(x) x(1) >= 0, @(x, y) y >= 0, -10, 10, "
    "'N', 200, 'Seed', 1);")
assert ok
assert field(info, "nSkippedPre") > 0
assert field(info, "nChecked") + field(info, "nSkippedPre") \
    == 200

# Buggy f(x) = x - 1 breaks y >= 0 for x < 1; the witness
# shrinks all the way to the simple point x = 0, y = -1.
ok, info = run(
    "[ok, info] = contractcheck(@(x) x(1) - 1, "
    "@(x) x(1) >= 0, @(x, y) y >= 0, 0, 100, 'Seed', 1);")
assert not ok
assert info["violationKind"] == "post"
assert float(info["shrunk"][0, 0]) == 0
assert float(info["yOut"][0, 0]) == -1

# Vacuous contract: precondition never satisfied on the box.
ok, info = run(
    "[ok, info] = contractcheck(@(x) x(1), "
    "@(x) x(1) > 1000, @(x, y) true, 0, 10);")
assert not ok
assert field(info, "vacuous") == 1
assert field(info, "nChecked") == 0

# Invariant on input and output: swapping coordinates keeps
# the sum; adding to one coordinate breaks it.
ok, info = run(
    "[ok, info] = contractcheck(@(x) [x(2), x(1)], "
    "@(x) true, @(x, y) true, [0 0], [10 10], "
    "'Invariant', @(v) abs(v(1) + v(2) - 10.5) < 1e-12, "
    "'N', 200, 'Seed', 1);")
# Input invariant x1 + x2 = 10.5 is never sampled (boundary
# sums are 0, 20, 10), so this is vacuous rather than a pass.
assert not ok and field(info, "vacuous") == 1
ok, info = run(
    "[ok, info] = contractcheck(@(x) [x(1) + 1, x(2)], "
    "@(x) true, @(x, y) true, [0 0], [10 10], "
    "'Invariant', @(v) v(1) <= 10, 'Seed', 1);")
assert not ok
assert info["violationKind"] == "invariant"
shrunk = [float(v) for v in info["shrunk"][0]]
assert shrunk[0] > 9, shrunk
assert float(info["yOut"][0, 0]) > 10

# f throwing under a satisfied precondition is a violation.
ok, info = run(
    "[ok, info] = contractcheck(@(x) x(2), @(x) true, "
    "@(x, y) true, 0, 1, 'N', 20);")
assert not ok
assert info["violationKind"] == "error"

expect_error(
    "[ok, info] = contractcheck(@(x) x, @(x) true, "
    "@(x, y) true, 5, 1);")
expect_error(
    "[ok, info] = contractcheck(3, @(x) true, "
    "@(x, y) true, 0, 1);")
print("phase 939 contractcheck: all tests passed")
