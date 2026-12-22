#!/usr/bin/env python3
"""Phase 548 tests: smed. Hand-computed expected values."""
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

# Internal 10+20+15 = 45, converted 4+10 = 14, setup after 31,
# external 5 -> 19, reduction 14/45 = 31.111%.
src = "[setup, info] = smed([10 20 5 15], [1 1 0 1], [4 10 0 0]); "
assert num(src + "x = setup;") == 31
assert num(src + "x = info.setupBeforeMin;") == 45
assert num(src + "x = info.externalAfterMin;") == 19
assert abs(num(src + "x = info.reductionPct;") - 1400/45) < 1e-9
# Remaining internal [6 10 0 15]: Pareto order 4,2,1 with shares
# 15/31, 25/31, 1.
order = val(src + "x = info.paretoOrder;", "x")
assert [float(v) for v in order[0]] == [4, 2, 1]
share = val(src + "x = info.paretoCumulativeShare;", "x")
assert abs(float(share[0, 0]) - 15/31) < 1e-12
assert abs(float(share[0, 2]) - 1) < 1e-12
assert bool(val(src + "x = info.singleMinute;", "x")[0, 0]) is False
# Full conversion to under 10 min is single-minute.
src2 = "[s, i] = smed([30 5], [1 0], [25 0]); "
assert num(src2 + "x = s;") == 5
assert bool(val(src2 + "x = i.singleMinute;", "x")[0, 0]) is True
expect_error("[s, i] = smed([10 5], [1 0], [0 3]);")
expect_error("[s, i] = smed([10 5], [1 2]);")
print("phase 548 smed: all tests passed")
