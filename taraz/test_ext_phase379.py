#!/usr/bin/env python3
"""Phase 379 tests: fracode. Mittag-Leffler / exact power laws."""
import math

from mr import run_source, EvalError


def val(src, var):
    return run_source(src).env[var]


def expect_error(src):
    try:
        run_source(src)
    except EvalError:
        return
    raise AssertionError(f"expected EvalError: {src}")

# D^0.5 y = -y, y(0)=1: y(1)=E_0.5(-1)=exp(1)*erfc(1).
src = "[t, y] = fracode(0.5, @(t,y) -y, [0 1], 1, 0.002); "
exact = math.e * math.erfc(1)
assert abs(val(src, "y")[-1, 0] - exact) < 2e-3
# alpha=1 recovers exp decay.
src2 = "[t, y] = fracode(1, @(t,y) -y, [0 1], 1, 0.001); "
assert abs(val(src2, "y")[-1, 0] - math.exp(-1)) < 1e-5
# Constant forcing: D^0.5 y = 1, y(0)=0 => y=t^0.5/Gamma(1.5).
src3 = "[t, y] = fracode(0.5, @(t,y) 1, [0 1], 0, 0.001); "
assert abs(val(src3, "y")[-1, 0] - 2 / math.sqrt(math.pi)) < 2e-3
# Manufactured y=t^2: D^0.8 y = Gamma(3)/Gamma(2.2) t^1.2.
coef = math.gamma(3) / math.gamma(2.2)
src4 = f"[t, y] = fracode(0.8, @(t,y) {coef:.15g}*t^1.2, [0 1], 0," \
       " 0.002); "
assert abs(val(src4, "y")[-1, 0] - 1) < 5e-3
# Fractional relaxation is slower than exponential at large t
# (algebraic tail): E_0.5(-sqrt(10)) > exp(-10).
src5 = "[t, y] = fracode(0.5, @(t,y) -y, [0 10], 1, 0.01); "
assert val(src5, "y")[-1, 0] > 0.1
expect_error("[t,y] = fracode(0, @(t,y) -y, [0 1], 1, 0.01);")
expect_error("[t,y] = fracode(1.5, @(t,y) -y, [0 1], 1, 0.01);")
print("phase 379 fracode: all tests passed")
