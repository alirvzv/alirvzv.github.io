#!/usr/bin/env python3
"""Phase 776 tests: bondduration (arbitrary cash flows).

Hand values: zero-coupon 100 at t=5, y=5% annual: price
100/1.05^5, Macaulay 5, modified 5/1.05, convexity 5*6/1.05^2.
Coupon bond checked against the annuity formula; duration checked
against a finite-difference price sensitivity.
"""
import math

from mr import run_source, EvalError


def run(src):
    env = run_source(src).env
    return float(env["price"][0, 0].real), env["info"].data[0][0]


def field(info, name):
    return float(info[name][0, 0].real)


def expect_error(src):
    try:
        run_source(src)
    except EvalError:
        return
    raise AssertionError(f"expected EvalError: {src}")


price, info = run("[price, info] = bondduration(5, 100, 0.05);")
assert abs(price - 100 / 1.05 ** 5) < 1e-12
assert abs(field(info, "macaulayDuration") - 5.0) < 1e-12
assert abs(field(info, "modifiedDuration") - 5 / 1.05) < 1e-12
assert abs(field(info, "convexity") - 30 / 1.05 ** 2) < 1e-12
assert abs(field(info, "dv01") - (5 / 1.05) * price * 1e-4) < 1e-14
# Par bond: coupon = yield, price = face, semiannual.
price, info = run("[price, info] = bondduration("
                  "[0.5 1 1.5 2 2.5 3], [3 3 3 3 3 103], 0.06, 2);")
assert abs(price - 100.0) < 1e-10, price
# Key-rate durations sum to modified duration.
kr = [float(v) for v in info["keyRateDurations"][0]]
assert abs(sum(kr) - field(info, "modifiedDuration")) < 1e-12
assert all(v > 0 for v in kr)
# Finite-difference check of modified duration and convexity.
def bond_price(y):
    p, _ = run(f"[price, info] = bondduration([1 2 3 4 5],"
               f" [5 5 5 5 105], {y!r});")
    return p


price, info = run("[price, info] = bondduration([1 2 3 4 5],"
                  " [5 5 5 5 105], 0.06);")
h = 1e-5
fd_mod = -(bond_price(0.06 + h) - bond_price(0.06 - h)) \
    / (2 * h * price)
assert abs(fd_mod - field(info, "modifiedDuration")) < 1e-6
fd_conv = (bond_price(0.06 + h) - 2 * price
           + bond_price(0.06 - h)) / (h ** 2 * price)
assert abs(fd_conv - field(info, "convexity")) < 1e-4
# Macaulay duration of a coupon bond is below maturity.
assert 0 < field(info, "macaulayDuration") < 5
expect_error("[price, info] = bondduration([1 2], [5], 0.05);")
expect_error("[price, info] = bondduration([0 1], [5 105], 0.05);")
expect_error("[price, info] = bondduration([1 2], [5 105], 0.05,"
             " 0);")
expect_error("[price, info] = bondduration([1 2], [5 -5], 0.0);")
print("phase 776 bondduration: all tests passed")
