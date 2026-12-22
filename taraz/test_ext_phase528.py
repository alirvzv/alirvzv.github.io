#!/usr/bin/env python3
"""Phase 528 tests: sixsigma2. Hand-computed / reference values."""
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

# Steps: DPMO 12/5000*1e6=2400 and 8/3000*1e6=2666.7;
# overall 20/8000*1e6=2500, sigma=Phi^-1(0.9975)+1.5=4.3070.
src = "[tbl, info] = sixsigma2([12 1000 5; 8 1000 3]); "
assert abs(num(src + "x = tbl(1,5);") - 2400) < 1e-9
assert abs(num(src + "x = tbl(2,5);") - 8000 / 3) < 1e-6
assert abs(num(src + "x = info.DPMO;") - 2500) < 1e-9
assert abs(num(src + "x = info.sigmaLevel;") - 4.30703) < 1e-4
assert abs(num(src + "x = info.Zlt;") - 2.80703) < 1e-4
# RTY = exp(-0.012)*exp(-0.008) = exp(-0.02).
assert abs(num(src + "x = info.RTY;") - math.exp(-0.02)) < 1e-9
assert abs(num(src + "x = info.normalizedYield;")
           - math.exp(-0.01)) < 1e-9
# 6-sigma DPMO = (1-Phi(4.5))*1e6 = 3.3977; budget over 8000
# opportunities = 0.02718 defects; reduction factor 20/0.02718.
assert abs(num(src + "x = info.dpmoAtTarget;") - 3.39767) < 1e-4
assert abs(num(src + "x = info.defectBudget;") - 0.02718) < 1e-4
assert num(src + "x = info.reductionFactor;") > 700
# Poisson CI brackets the point estimate.
ci = val(src + "x = info.dpmoCI;", "x")
assert ci[0, 0] < 2500 < ci[0, 1]
sci = val(src + "x = info.sigmaCI;", "x")
assert sci[0, 0] < 4.30703 < sci[0, 1]
# Single step, opportunities default 1: 34/10000 -> 3400 DPMO.
src1 = "[tbl, info] = sixsigma2([34 10000]); "
assert abs(num(src1 + "x = info.DPMO;") - 3400) < 1e-9
expect_error("[t, i] = sixsigma2([5 2 2]);")
expect_error("[t, i] = sixsigma2([-1 100 1]);")
print("phase 528 sixsigma2: all tests passed")
