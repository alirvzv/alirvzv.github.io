#!/usr/bin/env python3
"""Phase 547 tests: kanban. Hand-computed expected values."""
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

# D*L*(1+S) = 100*2*1.1 = 220; cards = ceil(220/20) = 11;
# max inventory 220, safety stock 20, CONWIP ceil(100*3) = 300,
# avg approx 20 + 220/2 = 130.
src = "[cards, info] = kanban(100, 2, 20, 0.1, 3); "
assert num(src + "x = cards;") == 11
assert num(src + "x = info.maxInventory;") == 220
assert abs(num(src + "x = info.reorderPoint;") - 220) < 1e-9
assert abs(num(src + "x = info.safetyStock;") - 20) < 1e-9
assert num(src + "x = info.conwipCap;") == 300
assert abs(num(src + "x = info.avgInventoryApprox;") - 130) < 1e-9
# Exact division must not round up: 50*2*1.0/25 = 4 cards.
assert num("[c, i] = kanban(50, 2, 25, 0); x = c;") == 4
expect_error("[c, i] = kanban(100, 2, 0, 0.1);")
expect_error("[c, i] = kanban(100, 2, 20, -0.1);")
print("phase 547 kanban: all tests passed")
