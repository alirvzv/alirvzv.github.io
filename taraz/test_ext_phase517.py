#!/usr/bin/env python3
"""Phase 517 tests: cusum2. Hand-computed / reference values."""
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

# z = (x-10)/0.5 = [0.2 -0.2 0.4 2.2 2.6 2.4 2.8], k=0.5:
# C+ = 0,0,0,1.7,3.8,5.7,8.0 -> first signal (>5) at sample 6.
src = "[tbl, info] = cusum2([10.1 9.9 10.2 11.1 11.3 11.2 11.4], 10, 0.5); "
assert abs(num(src + "x = tbl(4,3);") - 1.7) < 1e-9
assert abs(num(src + "x = tbl(7,3);") - 8.0) < 1e-9
assert num(src + "x = info.firstSignal;") == 6
assert num(src + "x = info.signalCount;") == 2
assert num(src + "x = info.minCminus;") == 0
# Tabulated ARL (Montgomery): k=0.5, h=5 -> ARL0=465, ARL(1)=10.4.
assert abs(num(src + "x = info.ARL0;") - 465) < 15
assert abs(num(src + "x = info.ARLShift;") - 10.4) < 0.6
# V-mask: slope k*sigma=0.25, lead h/k=10, half-angle atan(0.5).
assert abs(num(src + "x = info.maskSlope;") - 0.25) < 1e-12
assert abs(num(src + "x = info.maskLeadSamples;") - 10) < 1e-12
assert abs(num(src + "x = info.maskHalfAngleDeg;")
           - math.degrees(math.atan(0.5))) < 1e-9
# Downward shift mirrors: C- reaches -8.
srcd = "[tbl, info] = cusum2([9.9 10.1 9.8 8.9 8.7 8.8 8.6], 10, 0.5); "
assert abs(num(srcd + "x = info.minCminus;") + 8.0) < 1e-9
assert num(srcd + "x = info.firstSignal;") == 6
# FIR head start 0.5*h: C+ starts at 2.5, sample1: 2.5+0.2-0.5=2.2.
srcf = "[tbl, info] = cusum2([10.1 10.1], 10, 0.5, 'HeadStart', 0.5); "
assert abs(num(srcf + "x = tbl(1,3);") - 2.2) < 1e-9
expect_error("[t, i] = cusum2([1 2], 0, -1);")
expect_error("[t, i] = cusum2([1 2], 0, 1, 'k', 0);")
expect_error("[t, i] = cusum2([1 2], 0, 1, 'HeadStart', 1);")
print("phase 517 cusum2: all tests passed")
