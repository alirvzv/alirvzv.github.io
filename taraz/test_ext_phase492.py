#!/usr/bin/env python3
"""Phase 492 tests: consignment. Hand-computed / independent expected values."""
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


# Central fractile (1+9)/(1+9+0.2+0.8) = 10/11, retailer fractile
# 1/1.2 = 5/6; mean lead demand 100, sd 10*sqrt(2).
src = "[S, cost, info] = consignment(50, 10, 2, 0.2, 0.8, 1, 9); "
assert abs(num(src + "x = info.fractileCentral;") - 10 / 11) < 1e-12
assert abs(num(src + "x = info.fractileRetailer;") - 5 / 6) < 1e-12
assert num(src + "x = S;") > num(src + "x = info.Sretailer;")
# Centralisation saves in total and a Pareto fee range exists:
# feeLow <= feeHigh and feeHigh - feeLow = saving.
saving = num(src + "x = info.saving;")
assert saving > 0
lo = num(src + "x = info.feeLow;"); hi = num(src + "x = info.feeHigh;")
assert lo <= hi
assert abs((hi - lo) - saving) < 1e-9
assert bool(val(src + "x = info.paretoPossible;", "x")[0, 0]) is True
assert abs(num(src + "x = cost;")
           - (num(src + "x = info.retailerCostCentral;")
              + num(src + "x = info.supplierCostCentral;"))) < 1e-12
# Proportional costs (pr/hr = ps/hs): fractiles coincide, no saving.
src = "[S, cost, info] = consignment(50, 10, 2, 0.2, 0.8, 2, 8); "
assert abs(num(src + "x = info.saving;")) < 1e-9
assert abs(num(src + "x = S;") - num(src + "x = info.Sretailer;")) < 1e-9
expect_error("[S] = consignment(50, 10, 2, 0, 0, 1, 9);")
expect_error("[S] = consignment(50, -10, 2, 0.2, 0.8, 1, 9);")
print("phase 492 consignment: all tests passed")
