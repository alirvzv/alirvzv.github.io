#!/usr/bin/env python3
"""Phase 489 tests: perishable. Hand-computed / independent expected values."""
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


# Deterministic demand 2 every period: S = 2, zero cost, zero waste.
src = "[S, cost, info] = perishable([0 0 1], 2, 1, 20, 5); "
assert num(src + "x = S;") == 2
assert abs(num(src + "x = cost;")) < 1e-12
assert abs(num(src + "x = info.expWaste;")) < 1e-12
# Shelf life 1, demand 0/1 equally likely, h = 1, p = 3, w = 0:
# S = 1 costs E[leftover] = 0.5; S = 0 costs 3*0.5 = 1.5.
src = "[S, cost, info] = perishable([0.5 0.5], 1, 1, 3, 0); "
assert num(src + "x = S;") == 1
assert abs(num(src + "x = cost;") - 0.5) < 0.02
# Longer shelf life cannot hurt (same demand stream): cost at
# shelf 3 <= cost at shelf 1 for the help-example demand.
c1 = num("[S, cost] = perishable([0.1 0.2 0.4 0.2 0.1], 1, 1, 20, 5); x = cost;")
c3 = num("[S, cost] = perishable([0.1 0.2 0.4 0.2 0.1], 3, 1, 20, 5); x = cost;")
assert c3 <= c1 + 0.05
# Cost curve is minimised at the reported S.
src = "[S, cost, info] = perishable([0.1 0.2 0.4 0.2 0.1], 2, 1, 20, 5); "
curve = val(src + "x = info.costByS;", "x").ravel()
cands = val(src + "x = info.candidates;", "x").ravel()
assert abs(curve.min() - num(src + "x = cost;")) < 1e-12
assert cands[int(curve.argmin())] == num(src + "x = S;")
expect_error("[S] = perishable([0.5 0.4], 2, 1, 20, 5);")
expect_error("[S] = perishable([0.5 0.5], 0, 1, 20, 5);")
expect_error("[S] = perishable([0.5 0.5], 2, 1, 0, 5);")
print("phase 489 perishable: all tests passed")
