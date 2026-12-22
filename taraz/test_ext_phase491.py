#!/usr/bin/env python3
"""Phase 491 tests: vendor_managed. Hand-computed / independent expected values."""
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


# No review delay and no forecast error: regimes identical, saving 0.
src = "[S, cost, info] = vendor_managed(100, 20, 2, 0, 0, 1, 9, 5); "
assert abs(num(src + "x = info.saving;")) < 1e-12
assert abs(num(src + "x = S;") - num(src + "x = info.Sretailer;")) < 1e-12
assert bool(val(src + "x = info.adopt;", "x")[0, 0]) is False
# Hand level: cf = 9/10, z = 1.2815516, sd = 20*sqrt(2),
# S = 200 + z*sd.
assert abs(num(src + "x = S;")
           - (200 + 1.2815515655446004 * 20 * math.sqrt(2))) < 1e-9
# Help example: saving positive, break-even fee equals saving,
# net gain = saving - fee, adopt true at fee 5 if saving exceeds it.
src = "[S, cost, info] = vendor_managed(100, 20, 2, 1, 0.25, 1, 9, 5); "
saving = num(src + "x = info.saving;")
assert saving > 0
assert abs(num(src + "x = info.breakEvenFee;") - saving) < 1e-12
assert abs(num(src + "x = info.netGain;") - (saving - 5)) < 1e-12
assert bool(val(src + "x = info.adopt;", "x")[0, 0]) is (saving > 5)
assert num(src + "x = info.Sretailer;") > num(src + "x = S;")
assert num(src + "x = info.fillRateVmi;") >= num(
    src + "x = info.fillRateTraditional;") - 1e-12
# A fee above the saving is rejected.
src = "[S, cost, info] = vendor_managed(100, 20, 2, 1, 0.25, 1, 9, 100000); "
assert bool(val(src + "x = info.adopt;", "x")[0, 0]) is False
expect_error("[S] = vendor_managed(100, 20, 2, 1, -0.1, 1, 9);")
expect_error("[S] = vendor_managed(100, 20, 2, 1, 0.25, 0, 9);")
print("phase 491 vendor_managed: all tests passed")
