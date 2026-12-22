#!/usr/bin/env python3
"""Phase 493 tests: dropship. Hand-computed expected values."""
import math

from mr import run_source, EvalError


def val(src, var):
    return run_source(src).env[var]


def num(src, var="x"):
    return float(val(src, var)[0, 0])


def expect_error(src):
    try:
        run_source(src)
    except EvalError:
        return
    raise AssertionError(f"expected EvalError: {src}")

# Premium + delay >= p: programme can never pay, Q is the plain
# newsvendor at cf = 20/22, z = Phi^-1(10/11) = 1.3351777.
src = "[Q, cost, info] = dropship(100, 30, 2, 20, 25, 0, 1); "
assert bool(val(src + "x = info.adopt;", "x")[0, 0]) is False
assert abs(num(src + "x = Q;") - (100 + 30 * 1.3351777361189365)) < 1e-9
# Help example: cu falls to 6+1 = 7, cf = 7/9, z = 0.7647097,
# Q = 100 + 30*z; adoption pays at fee 10.
src = "[Q, cost, info] = dropship(100, 30, 2, 20, 6, 10, 1); "
assert bool(val(src + "x = info.adopt;", "x")[0, 0]) is True
assert abs(num(src + "x = info.fractile;") - 7 / 9) < 1e-12
assert num(src + "x = Q;") < num(src + "x = info.QnoDropship;")
assert num(src + "x = info.expDropshipUnits;") > 0
assert num(src + "x = info.expShortage;") == 0
assert abs(num(src + "x = info.saving;")
           - (num(src + "x = info.costNoDropship;")
              - num(src + "x = cost;"))) < 1e-12
# Fee above break-even flips the decision back.
be = num(src + "x = info.breakEvenFee;")
src2 = f"[Q, cost, info] = dropship(100, 30, 2, 20, 6, {be + 100}, 1); "
assert bool(val(src2 + "x = info.adopt;", "x")[0, 0]) is False
expect_error("[Q] = dropship(100, 30, 0, 20, 6, 10);")
expect_error("[Q] = dropship(100, 30, 2, 20, -6, 10);")
print("phase 493 dropship: all tests passed")
