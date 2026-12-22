#!/usr/bin/env python3
"""Phase 487 tests: base_stock. Hand-computed / independent expected values."""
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


# Unit sizes -> lead demand Poisson(lam*lead) = Poisson(2).
# CDF: P(D<=3) = 0.8571 < 0.9 <= P(D<=4) = 0.9473, so S = 4 at
# cf = p/(p+h) = 9/10.
src = "[S, cost, info] = base_stock(1, [1], 2, 1, 9); "
assert num(src + "x = S;") == 4
assert abs(num(src + "x = info.meanLeadDemand;") - 2) < 1e-12
assert abs(num(src + "x = info.varLeadDemand;") - 2) < 1e-12
# Independent Poisson sums for on-hand and shortage at S = 4.
pmf = [math.exp(-2) * 2 ** k / math.factorial(k) for k in range(60)]
short = sum(max(k - 4, 0) * pmf[k] for k in range(60))
onhand = sum(max(4 - k, 0) * pmf[k] for k in range(60))
assert abs(num(src + "x = info.expShortage;") - short) < 1e-9
assert abs(num(src + "x = info.expOnHand;") - onhand) < 1e-9
assert abs(num(src + "x = cost;") - (onhand + 9 * short)) < 1e-9
assert abs(num(src + "x = info.cycleService;") - sum(pmf[:5])) < 1e-9
# Compound moments: E[size] = 1.5, E[size^2] = 2.5, rate 2*3 = 6,
# mean = 9, var = 6*2.5 = 15; g(0) = exp(-6).
src = "[S, cost, info] = base_stock(2, [0.5 0.5], 3, 1, 19); "
assert abs(num(src + "x = info.meanLeadDemand;") - 9) < 1e-12
assert abs(num(src + "x = info.varLeadDemand;") - 15) < 1e-12
g = val(src + "x = info.leadPmf;", "x").ravel()
assert abs(g.sum() - 1) < 1e-12
assert abs(g[0] - math.exp(-6)) < 1e-12
assert abs(sum(k * g[k] for k in range(len(g))) - 9) < 1e-9
# Higher shortage cost never lowers S.
s1 = num("[S] = base_stock(2, [0.7 0.3], 3, 1, 4); x = S;")
s2 = num("[S] = base_stock(2, [0.7 0.3], 3, 1, 99); x = S;")
assert s2 >= s1
expect_error("[S] = base_stock(1, [0.5 0.4], 2, 1, 9);")
expect_error("[S] = base_stock(1, [1], 2, 0, 9);")
expect_error("[S] = base_stock(-1, [1], 2, 1, 9);")
print("phase 487 base_stock: all tests passed")
