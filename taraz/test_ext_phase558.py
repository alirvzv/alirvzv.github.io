#!/usr/bin/env python3
"""Phase 558 tests: lighting. Hand-computed expected values."""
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

# E = 10*3000*0.6*0.8/50 = 288 lux; per lamp 28.8 lux;
# required for 300 lux = ceil(300/28.8) = 11; power 300 W,
# density 6 W/m2, efficacy 3000/30 = 100 lm/W.
src = "[lux, info] = lighting(3000, 10, 50, 0.6, 0.8, 300, 30); "
assert abs(num(src + "x = lux;") - 288) < 1e-9
assert abs(num(src + "x = info.luxPerLamp;") - 28.8) < 1e-9
assert num(src + "x = info.requiredLamps;") == 11
assert bool(val(src + "x = info.meetsTarget;", "x")[0, 0]) is False
assert num(src + "x = info.totalPowerW;") == 300
assert num(src + "x = info.powerDensityWm2;") == 6
assert num(src + "x = info.efficacyLmW;") == 100
# 11 lamps: 316.8 lux meets the target.
src2 = "[lux, i] = lighting(3000, 11, 50, 0.6, 0.8, 300); "
assert abs(num(src2 + "x = lux;") - 316.8) < 1e-9
assert bool(val(src2 + "x = i.meetsTarget;", "x")[0, 0]) is True
expect_error("[l, i] = lighting(3000, 10, 50, 1.2, 0.8);")
expect_error("[l, i] = lighting(3000, 10, 0, 0.6, 0.8);")
print("phase 558 lighting: all tests passed")
