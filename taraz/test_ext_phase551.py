#!/usr/bin/env python3
"""Phase 551 tests: work_sampling. Hand-computed expected values."""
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

# p = 0.8/0.2, N = 100, z(0.95) = 1.96; margin 1.96*sqrt(.16/100)
# = 0.0784; required ceil(1.96^2*0.16/0.05^2) = ceil(245.86) = 246.
src = "[props, info] = work_sampling([80 20], 0.95, 0.05); "
p = val(src + "x = props;", "x")
assert abs(float(p[0, 0]) - 0.8) < 1e-12
assert abs(num(src + "x = info.zValue;") - 1.959964) < 1e-5
lo = val(src + "x = info.lower;", "x")
hi = val(src + "x = info.upper;", "x")
assert abs(float(lo[0, 0]) - (0.8 - 0.0784)) < 1e-3
assert abs(float(hi[0, 0]) - (0.8 + 0.0784)) < 1e-3
assert num(src + "x = info.requiredObsMax;") == 246
assert bool(val(src + "x = info.adequate;", "x")[0, 0]) is False
# 300 obs at same split is adequate for +-5%.
src2 = "[p, i] = work_sampling([240 60], 0.95, 0.05); "
assert bool(val(src2 + "x = i.adequate;", "x")[0, 0]) is True
expect_error("[p, i] = work_sampling([80 -20]);")
expect_error("[p, i] = work_sampling([80 20], 1.5);")
print("phase 551 work_sampling: all tests passed")
