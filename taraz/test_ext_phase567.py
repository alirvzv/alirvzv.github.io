#!/usr/bin/env python3
"""Phase 567 tests: routings. Hand-computed routing sheet."""
import numpy as np

from mr import run_source, EvalError


def val(src, var):
    return run_source(src).env[var]


def expect_error(src):
    try:
        run_source(src)
    except EvalError:
        return
    raise AssertionError(f"expected EvalError: {src}")

# Lot 100, allowance 10%:
# op1 centre1 run 0.1 setup 30 queue 60 move 10 wait 20
#   runTotal 10, lead 130, std/unit (0.3+0.1)*1.1 = 0.44
# op2 centre2 run 0.2 setup 15 queue 30 move 5 wait 10
#   runTotal 20, lead 80, std/unit (0.15+0.2)*1.1 = 0.385
# Total lead 210, std/unit 0.825. Loads: c1 40, c2 35 -> bottleneck 1.
src = ("[sheet, info] = routings([1 0.1 30 60 10 20; 2 0.2 15 30 5 10], "
       "'LotSize', 100, 'Allowance', 0.1); ")
sheet = val(src + "x = sheet;", "x")
assert sheet.shape == (2, 8)
assert np.allclose(sheet[0], [1, 30, 10, 60, 10, 20, 130, 0.44])
assert np.allclose(sheet[1], [2, 15, 20, 30, 5, 10, 80, 0.385])
assert abs(float(val(src + "x = info.totalLeadTime;", "x")[0, 0]) - 210) < 1e-9
assert abs(float(val(src + "x = info.standardTimePerUnit;", "x")[0, 0])
           - 0.825) < 1e-9
assert np.allclose(val(src + "x = info.centreLoad;", "x").ravel(), [40, 35])
assert float(val(src + "x = info.bottleneckCentre;", "x")[0, 0]) == 1

# Centre rates [10 20] per time unit: unit conversion cost
# 0.44*10 + 0.385*20 = 4.4 + 7.7 = 12.1.
src = ("[sheet, info] = routings([1 0.1 30 60 10 20; 2 0.2 15 30 5 10], "
       "'LotSize', 100, 'Allowance', 0.1, 'CentreRate', [10 20]); ")
assert abs(float(val(src + "x = info.unitConversionCost;", "x")[0, 0])
           - 12.1) < 1e-9

# Capacity: centre1 available 130 -> (130-30)/0.1 = 1000 units;
# centre2 available 215 -> (215-15)/0.2 = 1000 units.
src = ("[sheet, info] = routings([1 0.1 30; 2 0.2 15], 'LotSize', 100, "
       "'AvailableHours', [130 215]); ")
assert np.allclose(val(src + "x = info.capacityUnits;", "x").ravel(),
                   [1000, 1000])
assert abs(float(val(src + "x = info.maxUnitsPerPeriod;", "x")[0, 0])
           - 1000) < 1e-9

# Learning curve 80%, first unit 10, lot 2: unit times 10 and 8,
# run total 18, average 9.
src = ("[sheet, info] = routings([1 10 0], 'LotSize', 2, "
       "'LearningRate', 0.8); ")
sheet = val(src + "x = sheet;", "x")
assert np.allclose(sheet[0, 2], 18) and np.allclose(sheet[0, 7], 9)

# Two operations on one centre add their loads: (5+10)+(5+20)=40.
src = "[sheet, info] = routings([1 1 5; 1 2 5], 'LotSize', 10); "
assert np.allclose(val(src + "x = info.centreLoad;", "x").ravel(), [40])
assert abs(float(val(src + "x = info.totalLeadTime;", "x")[0, 0]) - 40) < 1e-9

# Efficiency 0.5 doubles rated load.
src = "[sheet, info] = routings([1 1 0], 'LotSize', 10, 'Efficiency', 0.5); "
assert np.allclose(val(src + "x = info.centreLoad;", "x").ravel(), [20])

expect_error("[s, i] = routings([1 0.1 30 60]);")          # 4 columns
expect_error("[s, i] = routings([0 0.1]);")                # centre 0
expect_error("[s, i] = routings([1 -0.1]);")
expect_error("[s, i] = routings([1 0.1], 'Allowance', 1);")
expect_error("[s, i] = routings([1 0.1], 'LearningRate', 1.2);")
print("phase 567 routings: all tests passed")
