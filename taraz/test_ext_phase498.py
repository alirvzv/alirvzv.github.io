#!/usr/bin/env python3
"""Phase 498 tests: coldchain. Hand-computed Q10 ageing."""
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

# Constant temperature at Tref: equivalent age = elapsed hours,
# MKT = that temperature, nothing above threshold.
src = "[remaining, info] = coldchain([30 4], 100, 4, 2.5, 8); "
assert abs(num(src + "x = remaining;") - 70) < 1e-12
assert abs(num(src + "x = info.equivalentAge;") - 30) < 1e-12
assert abs(num(src + "x = info.meanKineticTemp;") - 4) < 1e-9
assert num(src + "x = info.timeAboveThreshold;") == 0
assert bool(val(src + "x = info.spoiled;", "x")[0, 0]) is False
assert num(src + "x = info.requiredCoolingDeg;") == 0
# Ten degrees above Tref with Q10 = 2 ages twice as fast:
# 10 h at 14C = 20 equivalent hours at 4C.
src = "[remaining, info] = coldchain([10 14], 100, 4, 2, 8); "
assert abs(num(src + "x = info.equivalentAge;") - 20) < 1e-12
assert abs(num(src + "x = remaining;") - 80) < 1e-12
assert num(src + "x = info.timeAboveThreshold;") == 10
# Help example by hand: 10 h at 4 (rate 1) + 2 h at 12
# (rate 2.5^0.8) + 20 h at 4.
src = "[remaining, info] = coldchain([10 4; 2 12; 20 4], 100, 4, 2.5, 8); "
age = 30 + 2 * 2.5 ** 0.8
assert abs(num(src + "x = info.equivalentAge;") - age) < 1e-12
assert abs(num(src + "x = remaining;") - (100 - age)) < 1e-12
# MKT sits above the time-weighted mean temperature (Arrhenius
# weights hot segments more): mean = (10*4+2*12+20*4)/32 = 4.5.
assert num(src + "x = info.meanKineticTemp;") > 4.5
# Spoiled load: 200 h at Tref against 100 h shelf life; required
# cooling delta solves 200*2^(-delta/10) = 100 -> delta = 10.
src = "[remaining, info] = coldchain([200 4], 100, 4, 2, 8); "
assert abs(num(src + "x = remaining;") + 100) < 1e-12
assert bool(val(src + "x = info.spoiled;", "x")[0, 0]) is True
assert abs(num(src + "x = info.requiredCoolingDeg;") - 10) < 1e-6
expect_error("[r] = coldchain([10 4], 0, 4, 2.5);")
expect_error("[r] = coldchain([-1 4], 100, 4, 2.5);")
expect_error("[r] = coldchain([10 4], 100, 4, 0);")
print("phase 498 coldchain: all tests passed")
