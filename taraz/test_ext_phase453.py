#!/usr/bin/env python3
"""Phase 453 tests: inventorysim. Hand-computed (s,S) runs."""
from mr import run_source, EvalError


def expect_error(src):
    try:
        run_source(src)
    except EvalError:
        return
    raise AssertionError(f"expected EvalError: {src}")

# Demand 2x4, s=3, S=10, lead 1, initial 10: end stock 8,6,4,2;
# position hits 2 <= 3 only in period 4, order 8.
# Costs [1 5 2 10]: holding 20, fixed 5, unit 16, shortage 0.
src = ("[ord, info] = inventorysim([2 2 2 2], 3, 10, 1, 10, "
       "[1 5 2 10]); x = [info.totalCost info.holdingCost "
       "info.fixedCost info.unitCost info.avgInventory "
       "info.fillRate info.orderCount info.endingInventory];")
r = run_source(src)
assert list(r.env["ord"].ravel()) == [0, 0, 0, 8]
assert list(r.env["x"].ravel()) == [41, 20, 5, 16, 5, 1, 1, 2]
# Stockout: demand [8 8], s=0, S=10, lead 2, initial 10.
# Period 1: stock 2, position 2 > 0, no order. Period 2: ship 2,
# backlog 6, position -6, order 16. Fill (8+2)/16, one stockout.
src2 = ("[ord, info] = inventorysim([8 8], 0, 10, 2, 10); "
        "x = [info.fillRate info.stockoutPeriods info.avgBacklog "
        "info.cycleService info.endingBacklog];")
r2 = run_source(src2)
assert list(r2.env["ord"].ravel()) == [0, 16]
assert list(r2.env["x"].ravel()) == [0.625, 1, 3, 0.5, 6]
# Lead 0 replenishes right after demand: demand 6, s=5, S=10,
# initial 10 -> stock 4 <= 5, order 6 arrives at once, end stock 10.
src3 = ("[ord, info] = inventorysim([6 6], 5, 10, 0, 10); "
        "x = [info.endingInventory info.fillRate];")
r3 = run_source(src3)
assert list(r3.env["ord"].ravel()) == [6, 6]
assert list(r3.env["x"].ravel()) == [10, 1]
expect_error("[ord, info] = inventorysim([2 2], 10, 3);")
expect_error("[ord, info] = inventorysim([2 -2], 3, 10);")
expect_error("[ord, info] = inventorysim([2 2], 3, 10, 1, 10, [1 2]);")
print("phase 453 inventorysim: all tests passed")
