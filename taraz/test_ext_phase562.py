#!/usr/bin/env python3
"""Phase 562 tests: aggregateplan. Hand-computed LP optima."""
import numpy as np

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

# One family, demand 100+100, 10 units/worker, 10 workers already
# employed, wage 50, material 2: regular production 100 each period,
# total = 2*10*50 wage + 200*2 material = 1400.
src = ("[prod, total, info] = aggregateplan([100 100], 'ProdPerWorker', 10, "
       "'InitialWorkers', 10, 'Wage', 50, 'MaterialCost', 2, "
       "'HireCost', 1000, 'FireCost', 1000); ")
assert np.allclose(val(src + "x = prod;", "x").ravel(), [100, 100])
assert abs(num(src + "x = total;") - 1400) < 1e-6
assert np.allclose(val(src + "x = info.workers;", "x").ravel(), [10, 10])
assert abs(num(src + "x = info.WageCost;") - 1000) < 1e-6

# Two families sharing labour, one period: 100/10 + 100/20 = 15
# workers at wage 10, hiring free -> total 150.
src = ("[prod, total, info] = aggregateplan([100; 100], "
       "'ProdPerWorker', [10 20], 'Wage', 10, 'OvertimeCost', 100); ")
assert abs(num(src + "x = total;") - 150) < 1e-6
assert abs(num(src + "x = info.PeakWorkers;") - 15) < 1e-6
assert np.allclose(val(src + "x = prod;", "x").ravel(), [100, 100])

# Subcontracting beats overtime: workforce capped at 10 (100 units),
# demand 150, overtime premium 8/unit, subcontract 5/unit capped 100.
# Regular 100 + subcontract 50, no overtime. Wage 0 isolates the rest:
# total = 50*5 = 250.
src = ("[prod, total, info] = aggregateplan(150, 'ProdPerWorker', 10, "
       "'InitialWorkers', 10, 'MaxWorkers', 10, 'OvertimeCost', 8, "
       "'SubCost', 5, 'SubCap', 100); ")
assert abs(num(src + "x = total;") - 250) < 1e-6
assert np.allclose(val(src + "x = info.subcontract;", "x").ravel(), [50])
assert np.allclose(val(src + "x = info.overtime;", "x").ravel(), [0])

# Level production with inventory beats chase when hiring is dear:
# demand [50 150], ppw 10, wage 10, hire/fire 500, holding 1.
# Level: 10 workers (already employed) both periods, produce 100+100, carry 50:
# wage 200 + holding 50 = 250. Chase: hire 10 more in period 2:
# wage 5*10+15*10=200 + hire 10*500 -> far worse.
src = ("[prod, total, info] = aggregateplan([50 150], 'ProdPerWorker', 10, "
       "'InitialWorkers', 10, 'Wage', 10, 'HireCost', 500, 'FireCost', 500, 'HoldingCost', 1, 'OvertimeCost', 100); ")
assert abs(num(src + "x = total;") - 250) < 1e-6, num(src + "x = total;")
assert np.allclose(val(src + "x = prod;", "x").ravel(), [100, 100])
assert np.allclose(val(src + "x = info.inventory;", "x").ravel(), [50, 0])

# Initial inventory covers demand: no production, no workers.
src = ("[prod, total] = aggregateplan([30 20], 'ProdPerWorker', 10, "
       "'InitialInventory', 50, 'Wage', 10); ")
assert np.allclose(val(src + "x = prod;", "x").ravel(), [0, 0])
assert abs(num(src + "x = total;")) < 1e-6

expect_error("[p, t] = aggregateplan([-1 2], 'ProdPerWorker', 10);")
expect_error("[p, t] = aggregateplan([10; 10], 'ProdPerWorker', [1 2 3]);")
expect_error("[p, t] = aggregateplan(100, 'SubCap', 10);")  # no SubCost
expect_error("[p, t] = aggregateplan(100, 'ProdPerWorker', 0);")
print("phase 562 aggregateplan: all tests passed")
