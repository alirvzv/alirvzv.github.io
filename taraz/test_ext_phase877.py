#!/usr/bin/env python3
"""Phase 877 tests: loopfusion.  sqrt, +1, square on [0 1 4]
is [1 4 9] by hand; one pass, naive three, temp traffic saved
(3-1)*3 elements*8 bytes*2 (read+write) = 96."""
import math

from mr import run_source, EvalError


def run(src):
    env = run_source(src).env
    return env["Y"], env["info"].data[0][0]


def field(info, name):
    return float(info[name][0, 0].real)


def expect_error(src):
    try:
        run_source(src)
    except EvalError:
        return
    raise AssertionError(f"expected EvalError: {src}")


Y, info = run("[Y, info] = loopfusion([0 1 4], "
              "{'sqrt', 'add:1', 'square'});")
assert [float(v) for v in Y[0]] == [1, 4, 9]
assert field(info, "passes") == 1
assert field(info, "naivePasses") == 3
assert field(info, "opsApplied") == 9
assert field(info, "tempBytesSaved") == 96
# Single op: no temp saved.
Y, info = run("[Y, info] = loopfusion([1 2], {'neg'});")
assert [float(v) for v in Y[0]] == [-1, -2]
assert field(info, "tempBytesSaved") == 0
# mul/pow chain and transcendental against math.
Y, info = run("[Y, info] = loopfusion([2], {'mul:3', 'pow:2'});")
assert float(Y[0, 0]) == 36
Y, info = run("[Y, info] = loopfusion([0], {'exp', 'log'});")
assert abs(float(Y[0, 0])) < 1e-12
Y, info = run("[Y, info] = loopfusion([1], {'sin'});")
assert abs(float(Y[0, 0]) - math.sin(1)) < 1e-12
# Matrix shape preserved.
Y, info = run("[Y, info] = loopfusion([1 2; 3 4], {'abs'});")
assert Y.shape == (2, 2)
expect_error("[Y, info] = loopfusion([1], {'frobnicate'});")
expect_error("[Y, info] = loopfusion([1], {'add'});")
expect_error("[Y, info] = loopfusion([1], {});")
print("phase 877 loopfusion: all tests passed")
