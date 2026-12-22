#!/usr/bin/env python3
"""Phase 941 tests: goldenmaster.  Captured outputs and
diverging rows are hand-computed."""
import math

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


# Capture: squares and cubes of 1, 2, 3.
ok, info = run(
    "[ok, info] = goldenmaster(@(x) [x(1)^2, x(1)^3], "
    "[1; 2; 3]);")
assert ok and field(info, "captured") == 1
assert [[float(v) for v in r] for r in info["golden"]] == \
    [[1, 1], [4, 8], [9, 27]]
assert field(info, "nFail") == 0

# Check against the captured master: same f passes.
ok, info = run(
    "[ok, info] = goldenmaster(@(x) [x(1)^2, x(1)^3], "
    "[1; 2; 3], [1 1; 4 8; 9 27]);")
assert ok and field(info, "captured") == 0
assert field(info, "maxDiff") == 0
assert info["failingRows"].size == 0

# Changed f: x^2 + (x>1) diverges on rows 2 and 3 only.
ok, info = run(
    "[ok, info] = goldenmaster(@(x) [x(1)^2 + (x(1) > 1), "
    "x(1)^3], [1; 2; 3], [1 1; 4 8; 9 27]);")
assert not ok
assert [float(v) for v in info["failingRows"][0]] == [2, 3]
assert field(info, "nFail") == 2
# Scaled diffs: row2 1/(1+4)=0.2, row3 1/(1+9)=0.1.
diffs = [float(v) for v in info["rowDiff"].ravel()]
assert diffs[0] == 0
assert abs(diffs[1] - 0.2) < 1e-12
assert abs(diffs[2] - 0.1) < 1e-12
assert abs(field(info, "maxDiff") - 0.2) < 1e-12
assert field(info, "worstRow") == 2

# Tolerance absorbs the change at Tol 0.5.
ok, info = run(
    "[ok, info] = goldenmaster(@(x) [x(1)^2 + (x(1) > 1), "
    "x(1)^3], [1; 2; 3], [1 1; 4 8; 9 27], 'Tol', 0.5);")
assert ok

# Error rows: x(2) exists only... f indexes x(2) on 1-D rows,
# so every row errors and capture is impossible.
expect_error(
    "[ok, info] = goldenmaster(@(x) x(2), [1; 2]);")
# Mixed: division index trick -- f errors when x(1) is 2 via
# indexing a 1-element row at position x(1).
ok, info = run(
    "[ok, info] = goldenmaster(@(x) x(x(1)), [1; 2; 1]);")
assert not ok
assert [float(v) for v in info["errorRows"][0]] == [2]
golden = [[float(v) for v in r] for r in info["golden"]]
assert golden[0] == [1] and math.isnan(golden[1][0])
assert golden[2] == [1]
# Checking the same behaviour against that master passes:
# NaN agrees with NaN.
ok, info = run(
    "[ok, info] = goldenmaster(@(x) x(x(1)), [1; 2; 1], "
    "[1; NaN; 1]);")
assert ok

expect_error(
    "[ok, info] = goldenmaster(@(x) x(1), [1; 2], [1]);")
expect_error(
    "[ok, info] = goldenmaster(@(x) [x(1), x(1)], [1; 2], "
    "[1; 2]);")
expect_error("[ok, info] = goldenmaster(3, [1; 2]);")
print("phase 941 goldenmaster: all tests passed")
