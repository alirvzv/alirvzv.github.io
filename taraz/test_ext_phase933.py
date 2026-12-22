#!/usr/bin/env python3
"""Phase 933 tests: difftest.  Divergence boundaries and counts
are hand-known."""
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


# Identical implementations agree everywhere.
ok, info = run(
    "[ok, info] = difftest(@(x) x(1)^2, @(x) x(1)*x(1), "
    "-5, 5, 'Seed', 1);")
assert ok and field(info, "nMismatch") == 0
assert field(info, "maxDiff") == 0
assert info["counterexample"].size == 0

# g adds 1 above x = 2: divergence boundary is exactly 2, and
# the shrunk witness sits just above it with outputs 4 and 5.
ok, info = run(
    "[ok, info] = difftest(@(x) x(1)^2, "
    "@(x) x(1)^2 + (x(1) > 2), 0, 10, 'Seed', 1);")
assert not ok and field(info, "nMismatch") >= 1
shrunk = float(info["shrunk"][0, 0])
assert 2 < shrunk < 2 + 1e-9, shrunk
assert abs(float(info["fOut"][0, 0]) - 4) < 1e-6
assert abs(float(info["gOut"][0, 0]) - 5) < 1e-6
assert field(info, "maxDiff") > 0

# Tolerance: a constant 1e-6 offset passes at Tol 1e-3 and
# fails at the default Tol 1e-9.
ok, info = run(
    "[ok, info] = difftest(@(x) x(1), @(x) x(1) + 1e-6, "
    "0, 1, 'Tol', 1e-3);")
assert ok
ok, info = run(
    "[ok, info] = difftest(@(x) x(1), @(x) x(1) + 1e-6, 0, 1);")
assert not ok and field(info, "nMismatch") == field(info, "nRun")

# NaN agrees with NaN, Inf with Inf.
ok, info = run(
    "[ok, info] = difftest(@(x) (x(1)-x(1))/(x(1)-x(1)), "
    "@(x) 0/0, 0, 1);")
assert ok
ok, info = run(
    "[ok, info] = difftest(@(x) 1/(x(1)-x(1)), @(x) Inf, 0, 1);")
assert ok

# One side throwing is a mismatch; both throwing is agreement.
ok, info = run(
    "[ok, info] = difftest(@(x) x(2), @(x) 0, 0, 1, 'N', 20);")
assert not ok
assert field(info, "nErrorMismatch") == 20
assert info["fOut"].size == 0
assert float(info["gOut"][0, 0]) == 0
ok, info = run(
    "[ok, info] = difftest(@(x) x(2), @(x) x(3), 0, 1, 'N', 20);")
assert ok and field(info, "nMismatch") == 0

# Vector outputs compare elementwise; a size change mismatches.
ok, info = run(
    "[ok, info] = difftest(@(x) [x(1), x(1)^2], "
    "@(x) [x(1), x(1)*x(1)], -3, 3);")
assert ok
ok, info = run(
    "[ok, info] = difftest(@(x) [x(1), x(1)], @(x) x(1), 0, 1);")
assert not ok

expect_error("[ok, info] = difftest(@(x) x, @(x) x, 5, 1);")
expect_error("[ok, info] = difftest(3, @(x) x, 0, 1);")
expect_error(
    "[ok, info] = difftest(@(x) x, @(x) x, 0, 1, 'Tol', -1);")
print("phase 933 difftest: all tests passed")
