#!/usr/bin/env python3
"""Phase 549 tests: oee. Hand-computed expected values."""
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

# Operating 420; A = 420/480 = 0.875; P = 0.5*760/420 = 0.904762;
# Q = 722/760 = 0.95; OEE = 0.752083; fully productive 0.5*722=361;
# performance loss 420-380 = 40; quality loss 0.5*38 = 19;
# loading 480/1440 = 1/3, TEEP = OEE/3.
src = "[v, info] = oee(480, 60, 0.5, 760, 722, 1440); "
assert abs(num(src + "x = info.availability;") - 0.875) < 1e-12
assert abs(num(src + "x = info.performance;") - 380/420) < 1e-12
assert abs(num(src + "x = info.quality;") - 0.95) < 1e-12
assert abs(num(src + "x = v;") - 0.875*(380/420)*0.95) < 1e-12
assert num(src + "x = info.fullyProductiveMin;") == 361
assert num(src + "x = info.performanceLossMin;") == 40
assert num(src + "x = info.qualityLossMin;") == 19
assert abs(num(src + "x = info.teep;") - num(src + "x = v;")/3) < 1e-12
# Perfect shift: OEE 1.
assert abs(num("[v, i] = oee(480, 0, 0.5, 960, 960); x = v;") - 1) < 1e-12
# Impossible counts flag performance over 100%, not capped.
src2 = "[v, i] = oee(480, 0, 0.5, 1200, 1200); "
assert bool(val(src2 + "x = i.performanceOver100;", "x")[0, 0]) is True
expect_error("[v, i] = oee(480, 60, 0.5, 700, 722);")
expect_error("[v, i] = oee(480, 480, 0.5, 700, 700);")
print("phase 549 oee: all tests passed")
