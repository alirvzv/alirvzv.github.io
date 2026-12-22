#!/usr/bin/env python3
"""Phase 555 tests: ergonomics. Hand-computed expected values."""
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

# Ideal lift: all multipliers 1 (FM at 0.2/min, <=1h is 1.00), so
# RWL = 23 kg and LI = 1 for a 23 kg load.
src = "[LI, info] = ergonomics(23, 25, 75, 25, 0, 0.2, 1, 'good'); "
assert abs(num(src + "x = info.rwlKg;") - 23) < 1e-9
assert abs(num(src + "x = LI;") - 1) < 1e-9
assert num(src + "x = info.riskLevel;") == 1
# H = 50 -> HM = 0.5; freq 1, <=1h -> FM = 0.94; RWL =
# 23*0.5*0.94 = 10.81; LI = 10/10.81 = 0.92507.
src2 = "[LI, info] = ergonomics(10, 50, 75, 25, 0, 1, 1, 'good'); "
assert abs(num(src2 + "x = info.HM;") - 0.5) < 1e-12
assert abs(num(src2 + "x = info.FM;") - 0.94) < 1e-12
assert abs(num(src2 + "x = info.rwlKg;") - 10.81) < 1e-9
assert abs(num(src2 + "x = LI;") - 10/10.81) < 1e-9
# Poor coupling CM = 0.90 and asymmetry 90 deg AM = 1-0.288=0.712.
src3 = "[LI, i] = ergonomics(10, 25, 75, 25, 90, 0.2, 1, 'poor'); "
assert abs(num(src3 + "x = i.AM;") - 0.712) < 1e-12
assert abs(num(src3 + "x = i.CM;") - 0.90) < 1e-12
expect_error("[LI, i] = ergonomics(10, 70, 75, 25, 0, 1, 1, 'good');")
expect_error("[LI, i] = ergonomics(10, 25, 75, 25, 0, 1, 1, 'bad');")
print("phase 555 ergonomics: all tests passed")
