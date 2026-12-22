#!/usr/bin/env python3
"""Phase 500 tests: procurement. Hand-computed TCO allocation."""
import math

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

# Effective unit costs by hand (defectCost 50, h 0.2):
# supplier 1: 10 + 0.01*50 + 0.2*10*7/365 = 10.5 + 14/365
# supplier 2:  9 + 0.08*50 + 0.2* 9*21/365 = 13   + 37.8/365
# Cheaper price loses on defects: fill supplier 1 to capacity 600,
# take 400 from supplier 2; both fixed costs are paid.
src = ("[alloc, cost, info] = procurement(1000, "
       "[10 600 0.01 7 500; 9 800 0.08 21 200], 50, 0.2); ")
eff = val(src + "x = info.effectiveUnitCost;", "x").ravel()
assert abs(eff[0] - (10.5 + 14 / 365)) < 1e-12
assert abs(eff[1] - (13 + 37.8 / 365)) < 1e-12
alloc = val(src + "x = alloc;", "x").ravel()
assert abs(alloc[0] - 600) < 1e-9 and abs(alloc[1] - 400) < 1e-9
expected = 600 * eff[0] + 400 * eff[1] + 700
assert abs(num(src + "x = cost;") - expected) < 1e-9
assert abs(num(src + "x = info.expDefects;") - (6 + 32)) < 1e-9
# Fixed cost can close a supplier: demand 100, supplier 2 is 1/unit
# cheaper but opening it costs 500 > 100 saved, so stay single-source.
src = ("[alloc, cost, info] = procurement(100, "
       "[10 1000 0 0 0; 9 1000 0 0 500], 50); ")
alloc = val(src + "x = alloc;", "x").ravel()
assert abs(alloc[0] - 100) < 1e-9 and abs(alloc[1]) < 1e-9
assert abs(num(src + "x = cost;") - 1000) < 1e-9
sel = val(src + "x = info.selected;", "x").ravel()
assert list(sel) == [1, 0]
# At demand 1000 the 500 fixed cost is worth paying (saves 1000).
src = ("[alloc, cost, info] = procurement(1000, "
       "[10 1000 0 0 0; 9 1000 0 0 500], 50); ")
alloc = val(src + "x = alloc;", "x").ravel()
assert abs(alloc[1] - 1000) < 1e-9
assert abs(num(src + "x = cost;") - 9500) < 1e-9
expect_error("[alloc] = procurement(2000, [10 600 0.01 7 500], 50);")
expect_error("[alloc] = procurement(100, [10 600 1.5 7 500], 50);")
expect_error("[alloc] = procurement(100, [10 600 0.01 7], 50);")
print("phase 500 procurement: all tests passed")
