#!/usr/bin/env python3
"""Phase 536 tests: breakeven. Hand-computed expected values."""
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

# CM = [20, 12], weighted CM = 0.6*20 + 0.4*12 = 16.8.
# Total units = 10000/16.8 = 595.238; per product [357.143, 238.095];
# revenue = 357.143*50 + 238.095*30 = 25000 exactly.
src = "[units, info] = breakeven(10000, [50 30], [30 18], [0.6 0.4]); "
assert abs(num(src + "x = info.weightedCM;") - 16.8) < 1e-12
assert abs(num(src + "x = info.totalUnits;") - 10000 / 16.8) < 1e-9
units = val(src + "x = units;", "x").ravel()
assert abs(units[0] - 0.6 * 10000 / 16.8) < 1e-9
assert abs(units[1] - 0.4 * 10000 / 16.8) < 1e-9
assert abs(num(src + "x = info.revenue;") - 25000) < 1e-6
# Profit at break-even volumes is zero (independent check).
profit = units[0] * 20 + units[1] * 12 - 10000
assert abs(profit) < 1e-9
ceil_units = val(src + "x = info.unitsCeil;", "x").ravel()
assert list(ceil_units) == [358.0, 239.0]
# Mix as ratio [3 2] normalizes to [0.6 0.4]: same total.
src = "[units, info] = breakeven(10000, [50 30], [30 18], [3 2]); "
assert abs(num(src + "x = info.totalUnits;") - 10000 / 16.8) < 1e-9
# Single product: FC 5000, CM 25 -> 200 units.
src = "[units, info] = breakeven(5000, 50, 25); x = units;"
assert abs(float(val(src, "x").ravel()[0]) - 200) < 1e-12
# Target profit 6800: total = (10000+6800)/16.8 = 1000 units.
src = ("[units, info] = breakeven(10000, [50 30], [30 18], [0.6 0.4], "
       "'TargetProfit', 6800); ")
assert abs(num(src + "x = info.totalUnits;") - 1000) < 1e-9
# Actual 1000 units: margin of safety (1000-595.238)/1000 = 0.40476;
# profit = 1000*16.8-10000 = 6800; DOL = 16800/6800 = 2.4706.
src = ("[units, info] = breakeven(10000, [50 30], [30 18], [0.6 0.4], "
       "'ActualUnits', 1000); ")
assert abs(num(src + "x = info.marginOfSafety;")
           - (1000 - 10000 / 16.8) / 1000) < 1e-12
assert abs(num(src + "x = info.profitAtActual;") - 6800) < 1e-9
assert abs(num(src + "x = info.operatingLeverage;")
           - 16800 / 6800) < 1e-12
expect_error("[units, info] = breakeven(10000, [30 20], [35 25], "
             "[0.5 0.5]);")
expect_error("[units, info] = breakeven(10000, [50 30], [30 18], "
             "[0.6 0.4 0.1]);")
print("phase 536 breakeven: all tests passed")
