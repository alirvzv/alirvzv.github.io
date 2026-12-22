#!/usr/bin/env python3
"""Phase 569 tests: activitycost. Hand-allocated ABC example."""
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

# Resources [1000 600]; drivers R1 [75 25], R2 [50 50] ->
# activity costs A1 = 750+300 = 1050, A2 = 250+300 = 550.
# Activity drivers A1 [70 30] (rate 10.5), A2 [10 40] (rate 11).
# Object1 = 735+110 = 845; object2 = 315+440 = 755; total 1600.
src = ("[cost, info] = activitycost([1000 600], [75 25; 50 50], "
       "[70 30; 10 40], 'Units', [100 50]); ")
assert np.allclose(val(src + "x = info.activityCost;", "x").ravel(),
                   [1050, 550])
assert np.allclose(val(src + "x = info.rates;", "x").ravel(), [10.5, 11])
assert np.allclose(val(src + "x = cost;", "x").ravel(), [845, 755])
assert np.allclose(val(src + "x = info.unitCost;", "x").ravel(),
                   [8.45, 15.1])
assert abs(float(val(src + "x = info.absorbedCost;", "x")[0, 0])
           - 1600) < 1e-9
charges = val(src + "x = info.charges;", "x")
assert np.allclose(charges, [[735, 110], [315, 440]])

# Practical capacity: A1 capacity 140 (used 100) -> rate 7.5,
# unused 40 x 7.5 = 300 not loaded on products.
# A2 capacity 50 = used -> rate 11, unused 0.
# Object1 = 70*7.5+110 = 635; object2 = 225+440 = 665;
# absorbed 1300 + unused 300 = 1600.
src = ("[cost, info] = activitycost([1000 600], [75 25; 50 50], "
       "[70 30; 10 40], 'Capacity', [140 50]); ")
assert np.allclose(val(src + "x = info.rates;", "x").ravel(), [7.5, 11])
assert np.allclose(val(src + "x = cost;", "x").ravel(), [635, 665])
assert np.allclose(val(src + "x = info.unusedCost;", "x").ravel(), [300, 0])
assert abs(float(val(src + "x = info.absorbedCost;", "x")[0, 0])
           + 300 - 1600) < 1e-9

# Traditional single rate on base [80 20]: overhead [1280 320];
# distortion ABC-traditional = [845-1280, 755-320] = [-435, 435]:
# object 2 was subsidised by object 1 under the traditional method.
src = ("[cost, info] = activitycost([1000 600], [75 25; 50 50], "
       "[70 30; 10 40], 'TraditionalBase', [80 20]); ")
assert np.allclose(val(src + "x = info.traditionalOverhead;", "x").ravel(),
                   [1280, 320])
assert np.allclose(val(src + "x = info.distortion;", "x").ravel(),
                   [-435, 435])

# Direct cost adds on top of absorbed overhead.
src = ("[cost, info] = activitycost(100, 1, [30 70], "
       "'DirectCost', [10 20]); ")
assert np.allclose(val(src + "x = cost;", "x").ravel(), [40, 90])

expect_error("[c, i] = activitycost([100 50], [1 0], [10 10; 5 5]);")
expect_error("[c, i] = activitycost(100, [1 0], [0 0; 10 10]);")  # dead act
expect_error("[c, i] = activitycost(100, 1, [60 60], 'Capacity', 100);")
expect_error("[c, i] = activitycost(-100, 1, [1 1]);")
print("phase 569 activitycost: all tests passed")
