#!/usr/bin/env python3
"""Phase 563 tests: mrp2. Hand-computed MRP tables."""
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

# Safety stock: demand 50 in period 3, on hand 10, safety 5, lead 1
# -> net 45 received period 3, released period 2, projected [10 10 5].
src = ("[rel, rec, proj, info] = mrp2([0 0 50], 0, 1, 10, "
       "'SafetyStock', 5); ")
assert np.allclose(val(src + "x = rec;", "x").ravel(), [0, 0, 45])
assert np.allclose(val(src + "x = rel;", "x").ravel(), [0, 45, 0])
assert np.allclose(val(src + "x = proj;", "x").ravel(), [10, 10, 5])

# Wagner-Whitin: net [20 30 40], setup 50, holding 1. Optimum lots
# [50 0 40]: setup 100 + holding 30 (30 units one period) = 130,
# beating lot-for-lot (150) and one lot of 90 (50+30+80=160).
for rule in (5, 6, 7):   # LUC and PPB agree on this instance
    src = (f"[rel, rec, proj, info] = mrp2([20 30 40], 0, 0, 0, "
           f"'LotRule', {rule}, 'SetupCost', 50, 'HoldingCost', 1); ")
    assert np.allclose(val(src + "x = rec;", "x").ravel(), [50, 0, 40]), rule
    assert abs(float(val(src + "x = info.TotalCost;", "x")[0, 0]) - 130) < 1e-9

# Multi-level: parent demand 10 in period 4, 2 children each, child
# on hand 5 safety 3, leads [1 2]. Parent releases 10 in period 3;
# child gross 20 in period 3, net 18, released period 1.
src = ("[rel, rec, proj, info] = mrp2([0 0 0 10 0; 0 0 0 0 0], "
       "[0 2; 0 0], [1 2], [0 5], 'SafetyStock', [0 3]); ")
assert np.allclose(val(src + "x = rel(1,:);", "x").ravel(), [0, 0, 10, 0, 0])
assert np.allclose(val(src + "x = info.gross(2,:);", "x").ravel(),
                   [0, 0, 20, 0, 0])
assert np.allclose(val(src + "x = rec(2,:);", "x").ravel(), [0, 0, 18, 0, 0])
assert np.allclose(val(src + "x = rel(2,:);", "x").ravel(), [18, 0, 0, 0, 0])
assert np.allclose(val(src + "x = proj(2,:);", "x").ravel(), [5, 5, 3, 3, 3])
assert np.allclose(val(src + "x = info.lowLevel;", "x").ravel(), [1, 2])

# FOQ 25 against [10 10 10]: receipts [25 0 25], projected [15 5 20].
src = "[rel, rec, proj] = mrp2([10 10 10], 0, 0, 0, 'LotRule', 2, 'LotSize', 25); "
assert np.allclose(val(src + "x = rec;", "x").ravel(), [25, 0, 25])
assert np.allclose(val(src + "x = proj;", "x").ravel(), [15, 5, 20])

# POQ 2 periods against [10 20 30 40]: receipts [30 0 70 0].
src = "[rel, rec] = mrp2([10 20 30 40], 0, 0, 0, 'LotRule', 3, 'LotSize', 2); "
assert np.allclose(val(src + "x = rec;", "x").ravel(), [30, 0, 70, 0])

# Scrap 10%: to net 90 good units, order 100.
src = "[rel, rec, proj] = mrp2([0 90], 0, 1, 0, 'Scrap', 0.1); "
assert np.allclose(val(src + "x = rec;", "x").ravel(), [0, 100])
assert np.allclose(val(src + "x = proj;", "x").ravel(), [0, 0])

# Scheduled receipt 20 + on hand 10 against demand 50: net 20.
src = ("[rel, rec] = mrp2([0 50], 0, 0, 10, 'Scheduled', [0 20]); ")
assert np.allclose(val(src + "x = rec;", "x").ravel(), [0, 20])

# Past-due release: demand period 1 with lead 2 clamps to period 1
# and is reported as an exception.
src = "[rel, rec, proj, info] = mrp2([10 0], 0, 2, 0); "
assert np.allclose(val(src + "x = rel;", "x").ravel(), [10, 0])
assert np.allclose(val(src + "x = info.pastDue;", "x").ravel(), [10, 0])

# EOQ rule covers cumulative net demand in every period.
src = ("[rel, rec, proj] = mrp2(100*ones(1,6), 0, 0, 0, 'LotRule', 4, "
       "'SetupCost', 50, 'HoldingCost', 2); ")
proj = val(src + "x = proj;", "x").ravel()
assert np.all(proj >= -1e-9) and np.all(proj < 71)  # EOQ = 70.71

expect_error("[r, c] = mrp2([1 2], [0 1; 1 0], [1 1], [0 0]);")  # cycle
expect_error("[r, c] = mrp2([1 2], 0, 1, 0, 'LotRule', 9);")
expect_error("[r, c] = mrp2([1 2], 0, 1, 0, 'Scrap', 1);")
expect_error("[r, c] = mrp2([1 -2], 0, 1, 0);")
print("phase 563 mrp2: all tests passed")
