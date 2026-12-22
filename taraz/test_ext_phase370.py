#!/usr/bin/env python3
"""Phase 370 tests: hand-computed XNPV/MIRR/payback."""
import math

from mr import run_source, EvalError


def num(src):
    return float(run_source(src).env["x"][0, 0])


def expect_error(src):
    try:
        run_source(src)
    except EvalError:
        return
    raise AssertionError(f"expected EvalError: {src}")

# 2024 is leap: Jan1 2024 -> Jan1 2025 is 366 days, exponent 366/365
exp = -1000 + 1100 / 1.1 ** (366 / 365)
assert abs(num("x = xnpv(0.1, [-1000 1100], "
               "{'2024-01-01','2025-01-01'});") - exp) < 1e-9
# datenum dates agree with ISO dates
assert abs(num("x = xnpv(0.1, [-1000 1100], "
               "[datenum(2024,1,1) datenum(2025,1,1)]);") - exp) < 1e-9
# xnpv at the xirr of the same flows is zero (existing phase 243)
src = ("r = xirr([-1000 300 800], [datenum(2024,1,1) "
       "datenum(2024,7,1) datenum(2025,1,1)]); "
       "x = xnpv(r, [-1000 300 800], "
       "{'2024-01-01','2024-07-01','2025-01-01'});")
assert abs(num(src)) < 1e-6
# mirr: FV=300*1.12^2+400*1.12+500=1324.32, PV=1000, n-1=3
assert abs(num("x = mirr([-1000 300 400 500], 0.1, 0.12);")
           - (1.32432 ** (1 / 3) - 1)) < 1e-9
# mirr with both rates 0: (1200/1000)^(1/3)-1
assert abs(num("x = mirr([-1000 300 400 500], 0, 0);")
           - (1.2 ** (1 / 3) - 1)) < 1e-12
# payback: -100+40+40=-20, third 40 -> 2.5 periods
assert num("x = payback([-100 40 40 40]);") == 2.5
assert num("x = payback([-100 100]);") == 1.0
# discounted at 10%: cum after 3 inflows -0.526, 4th PV 27.321
pv = [40 / 1.1 ** i for i in (1, 2, 3, 4)]
exp = 3 + (100 - sum(pv[:3])) / pv[3]
assert abs(num("x = payback([-100 40 40 40 40], 0.1);") - exp) < 1e-9
assert math.isnan(num("x = payback([-100 10 10]);"))
expect_error("x = xnpv(-1, [1 2], {'2024-01-01','2025-01-01'});")
expect_error("x = xnpv(0.1, [1 2 3], {'2024-01-01','2025-01-01'});")
expect_error("x = mirr([100 200], 0.1, 0.1);")
expect_error("x = payback([-100 50], -2);")
print("phase 370 xnpv/mirr/payback: all tests passed")
