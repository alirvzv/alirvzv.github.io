#!/usr/bin/env python3
"""Phase 518 tests: ewma2. Hand-computed / reference values."""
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

# lambda=0.2, mu0=10: z1=10.02, z2=0.2*9.9+0.8*10.02=9.996.
src = "[tbl, info] = ewma2([10.1 9.9 10.2 11.1 11.3 11.2], 10, 0.5); "
assert abs(num(src + "x = tbl(1,2);") - 10.02) < 1e-9
assert abs(num(src + "x = tbl(2,2);") - 9.996) < 1e-9
# Exact first limit: L*sigma*sqrt(lam/(2-lam)*(1-(1-lam)^2))
# = 2.86*0.5*sqrt((0.2/1.8)*0.36) = 2.86*0.5*0.2 = 0.286.
assert abs(num(src + "x = tbl(1,4);") - 10.286) < 1e-9
# Steady-state half width 2.86*0.5*sqrt(0.2/1.8)=0.47667.
assert abs(num(src + "x = info.steadyUCL;")
           - (10 + 2.86 * 0.5 / 3)) < 1e-9
# Tabulated ARL: lambda=0.2, L=2.86 -> ARL0 ~ 370, ARL(1) ~ 9.8.
assert abs(num(src + "x = info.ARL0;") - 370) < 20
assert abs(num(src + "x = info.ARLShift;") - 9.8) < 1.0
# lambda=1 is the Shewhart chart: z=x, limits mu0 +/- L*sigma.
src1 = "[tbl, info] = ewma2([10 11.6], 10, 0.5, 'Lambda', 1, 'L', 3); "
assert abs(num(src1 + "x = tbl(2,2);") - 11.6) < 1e-12
assert abs(num(src1 + "x = tbl(2,4);") - 11.5) < 1e-9
assert num(src1 + "x = info.firstSignal;") == 2
# SteadyState limits from the start.
srcs = "[tbl, info] = ewma2([10.1], 10, 0.5, 'SteadyState', 1); "
assert abs(num(srcs + "x = tbl(1,4);") - (10 + 2.86 * 0.5 / 3)) < 1e-9
expect_error("[t, i] = ewma2([1 2], 0, 1, 'Lambda', 0);")
expect_error("[t, i] = ewma2([1 2], 0, 0);")
expect_error("[t, i] = ewma2([1 2], 0, 1, 'L', -2);")
print("phase 518 ewma2: all tests passed")
