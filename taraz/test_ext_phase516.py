#!/usr/bin/env python3
"""Phase 516 tests: spccharts. Hand-computed / reference values."""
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

# Xbar: subgroup means 10,11,10; grand 10.3333; Rbar=2; A2(4)=0.729
# limits 10.3333 +/- 1.458; sigmaWithin = 2/d2(4)=2/2.059.
src = "[tbl, info] = spccharts([10 11 9 10; 12 11 10 11; 9 10 11 10], 'xbar'); "
assert abs(num(src + "x = tbl(1,3);") - 8.875333) < 1e-5
assert abs(num(src + "x = tbl(1,4);") - 11.791333) < 1e-5
assert abs(num(src + "x = info.sigmaWithin;") - 2 / 2.059) < 1e-9
assert num(src + "x = info.outCount;") == 0
assert abs(num(src + "x = info.companionUCL;") - 2.282 * 2) < 1e-9
# R chart: center Rbar=2, UCL=D4(4)*2.
srcr = "[tbl, info] = spccharts([10 11 9 10; 12 11 10 11], 'r'); "
assert abs(num(srcr + "x = tbl(1,2);") - 2) < 1e-12
assert abs(num(srcr + "x = tbl(1,4);") - 4.564) < 1e-9
# S chart: s = sqrt(2), sqrt(2), 0 -> sbar=0.94281, UCL=B4(2)*sbar.
srcs = "[tbl, info] = spccharts([10 12; 11 13; 10 10], 's'); "
assert abs(num(srcs + "x = info.center;") - 2 * math.sqrt(2) / 3) < 1e-9
assert abs(num(srcs + "x = tbl(1,4);") - 3.267 * 2 * math.sqrt(2) / 3) < 1e-9
# p chart: pbar=6/300=0.02, half-width 3*sqrt(.02*.98/100)=0.042.
srcp = "[tbl, info] = spccharts([2 3 1], 'p', 100); "
assert abs(num(srcp + "x = info.center;") - 0.02) < 1e-12
assert abs(num(srcp + "x = tbl(1,4);") - 0.062) < 1e-9
assert num(srcp + "x = tbl(1,3);") == 0  # clipped
# np chart: center 2, half 3*sqrt(100*.02*.98)=4.2.
srcn = "[tbl, info] = spccharts([2 3 1], 'np', 100); "
assert abs(num(srcn + "x = tbl(1,4);") - 6.2) < 1e-9
# c chart: cbar=5, UCL=5+3*sqrt(5), LCL clipped to 0; 20 is out.
srcc = "[tbl, info] = spccharts([4 6 5 20], 'c'); "
assert abs(num(srcc + "x = info.center;") - 8.75) < 1e-12
src2 = "[tbl, info] = spccharts([4 6 5], 'c'); "
assert abs(num(src2 + "x = tbl(1,4);") - (5 + 3 * math.sqrt(5))) < 1e-9
assert num(src2 + "x = tbl(1,3);") == 0
# u chart: ubar=21/20=1.05, half=3*sqrt(1.05/10).
srcu = "[tbl, info] = spccharts([12 9], 'u', 10); "
assert abs(num(srcu + "x = tbl(1,4);") - (1.05 + 3 * math.sqrt(0.105))) < 1e-9
expect_error("[t, i] = spccharts([1 2 3], 'xbar');")
expect_error("[t, i] = spccharts([2 3], 'np', [100 50]);")
expect_error("[t, i] = spccharts([120 3], 'p', 100);")
expect_error("[t, i] = spccharts([1 2], 'zz');")
print("phase 516 spccharts: all tests passed")
