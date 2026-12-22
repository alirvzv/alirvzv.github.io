#!/usr/bin/env python3
"""Phase 534 tests: replacement. Hand-computed expected values."""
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

# Rate 0 hand example: marginal costs of defender
# MC = [100+(1000-800), 200+(800-600), 400+(600-300)] = [300 400 700].
# Challenger EUAC every life = 600 (see ext docstring arithmetic:
# (2000+100-1500)/1, (2000+200-1000)/2, (2000+300-500)/3).
# Keep while MC < 600: years 1-2, replace before year 3.
src = ("[keep, info] = replacement(0, 1000, [100 200 400], "
       "[800 600 300], 2000, [100 100 100], [1500 1000 500]); ")
assert num(src + "x = keep;") == 2
mc = val(src + "x = info.marginalCosts;", "x").ravel()
assert list(mc) == [300.0, 400.0, 700.0]
euac = val(src + "x = info.challengerEUAC;", "x").ravel()
assert list(euac) == [600.0, 600.0, 600.0]
assert num(src + "x = info.challengerMinEUAC;") == 600
assert val(src + "x = info.recommendation;", "x") == "keep then replace"
# Defender marginal cost already above challenger EUAC: replace now.
src = ("[keep, info] = replacement(0, 1000, [500 600], [500 0], "
       "2000, [100 100], [1500 1000]); ")
# MC1 = 500 + 500 = 1000 > EUAC 600.
assert num(src + "x = keep;") == 0
assert val(src + "x = info.recommendation;", "x") == "replace now"
# Cheap defender kept to the end of its remaining life.
src = ("[keep, info] = replacement(0, 1000, [50 60], [900 800], "
       "2000, [100 100], [1500 1000]); ")
assert num(src + "x = keep;") == 2
assert val(src + "x = info.recommendation;", "x") == \
    "keep to end of remaining life"
# With interest: MC1 = op + salvage drop + rate*salvageNow
# = 100 + 200 + 0.1*1000 = 400.  Challenger EUAC life 1 at 10%:
# PV = 2000 + 100/1.1 - 1500/1.1; A/P factor 1.1.
src = ("[keep, info] = replacement(0.1, 1000, [100 200 400], "
       "[800 600 300], 2000, [100 100 100], [1500 1000 500]); ")
mc = val(src + "x = info.marginalCosts;", "x").ravel()
assert abs(mc[0] - 400) < 1e-9
assert abs(mc[1] - (200 + 200 + 0.1 * 800)) < 1e-9
euac = val(src + "x = info.challengerEUAC;", "x").ravel()
assert abs(euac[0] - (2000 + 100 / 1.1 - 1500 / 1.1) * 1.1) < 1e-9
# Challenger economic life: EUAC falls then rises; best life is 2.
# Rate 0: life1 (1000+0-900)=100, life2 (1000+0-0)/2=500... build a
# falling-then-rising case: first 1000, op [0 0 900], salvage
# [500 400 0]: EUAC = [500, 300, 1900/3=633.3], best life 2.
src = ("[keep, info] = replacement(0, 0, [10000], [0], 1000, "
       "[0 0 900], [500 400 0]); ")
assert num(src + "x = info.challengerBestLife;") == 2
assert abs(num(src + "x = info.challengerMinEUAC;") - 300) < 1e-9
expect_error("[k, i] = replacement(0, 1000, [100 200], [800], 2000, "
             "[100], [500]);")
expect_error("[k, i] = replacement(0, -5, [100], [80], 2000, [100], "
             "[500]);")
print("phase 534 replacement: all tests passed")
