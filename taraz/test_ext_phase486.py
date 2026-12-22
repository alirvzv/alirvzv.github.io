#!/usr/bin/env python3
"""Phase 486 tests: mpnewsvendor. Hand-computed / independent expected values."""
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


# Unconstrained single product = plain newsvendor: cf = 9/10,
# z = Phi^-1(0.9) = 1.2815516, Q = 100 + 20*z.
src = "[Q, cost, info] = mpnewsvendor(100, 20, 9, 1, 2, 100000); "
assert abs(num(src + "x = Q;") - (100 + 20 * 1.2815515655446004)) < 1e-9
assert num(src + "x = info.lambda;") == 0
# Binding budget, two identical products: budget buys exactly mu each
# (z = 0, adjusted fractile 1/2), so (3 - lam*1)/4 = 1/2 -> lam = 1.
src = "[Q, cost, info] = mpnewsvendor([50 50], [10 10], [3 3], [1 1], [1 1], 100); "
q = val(src + "x = Q;", "x").ravel()
assert abs(q[0] - 50) < 1e-6 and abs(q[1] - 50) < 1e-6
assert abs(num(src + "x = info.lambda;") - 1.0) < 1e-6
assert abs(num(src + "x = info.spent;") - 100) < 1e-6
# At z = 0 shortage = leftover = sigma*phi(0) = 10/sqrt(2*pi) each.
assert abs(num(src + "x = cost;") - 2 * 4 * 10 / math.sqrt(2 * math.pi)) < 1e-6
# Help example: budget binds, spent equals budget, KKT service level
# equals the adjusted fractile for stocked products.
src = "[Q, cost, info] = mpnewsvendor([100 50], [20 10], [9 4], [1 1], [2 3], 260); "
assert num(src + "x = info.lambda;") > 0
assert abs(num(src + "x = info.spent;") - 260) < 1e-6
svc = val(src + "x = info.serviceLevel;", "x").ravel()
adj = val(src + "x = info.adjFractile;", "x").ravel()
assert all(abs(s - a) < 1e-9 for s, a in zip(svc, adj))
# Zero budget buys nothing.
src = "[Q, cost, info] = mpnewsvendor([100 50], [20 10], [9 4], [1 1], [2 3], 0); "
assert all(v == 0 for v in val(src + "x = Q;", "x").ravel())
expect_error("[Q] = mpnewsvendor([100 50], [20], [9 4], [1 1], [2 3], 260);")
expect_error("[Q] = mpnewsvendor(100, 20, 9, 1, 2, -5);")
expect_error("[Q] = mpnewsvendor(100, 20, 0, 1, 2, 260);")
print("phase 486 mpnewsvendor: all tests passed")
