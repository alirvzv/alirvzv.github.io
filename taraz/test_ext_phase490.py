#!/usr/bin/env python3
"""Phase 490 tests: spareparts. Hand-computed / independent expected values."""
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


# Single item, pipeline Poisson(1), budget buys at most 2 spares.
# EBO(2) = sum_{k>2} (k-2) e^-1/k! computed independently.
src = "[s, ebo, info] = spareparts(1, 1, 100, 200); "
assert num(src + "x = s;") == 2
ebo2 = sum((k - 2) * math.exp(-1) / math.factorial(k) for k in range(3, 60))
assert abs(num(src + "x = ebo;") - ebo2) < 1e-12
assert num(src + "x = info.spent;") == 200
# Ready rate P(D<=2) for Poisson(1) = e^-1 (1 + 1 + 1/2).
assert abs(num(src + "x = info.readyRate;") - 2.5 * math.exp(-1)) < 1e-12
# Two items: brute-force every affordable allocation independently
# and compare the optimal total EBO (DP must match enumeration).
lam = [0.5, 0.1]; rep = [4, 10]; unit = [100, 500]; budget = 2000
def ebo_i(i, s):
    m = lam[i] * rep[i]
    return sum(max(k - s, 0) * math.exp(-m) * m ** k / math.factorial(k)
               for k in range(80))
best = min(ebo_i(0, s0) + ebo_i(1, s1)
           for s0 in range(budget // unit[0] + 1)
           for s1 in range(budget // unit[1] + 1)
           if s0 * unit[0] + s1 * unit[1] <= budget)
src = "[s, ebo, info] = spareparts([0.5 0.1], [4 10], [100 500], 2000); "
assert abs(num(src + "x = ebo;") - best) < 1e-9
assert num(src + "x = info.spent;") <= 2000
# Zero budget: no spares, EBO = pipeline means 2 + 1 = 3.
src = "[s, ebo, info] = spareparts([0.5 0.1], [4 10], [100 500], 0); "
assert abs(num(src + "x = ebo;") - 3) < 1e-12
expect_error("[s] = spareparts([0.5], [4], [99.5], 2000);")
expect_error("[s] = spareparts([0.5 0.1], [4], [100 500], 2000);")
expect_error("[s] = spareparts([0.5], [4], [100], -1);")
print("phase 490 spareparts: all tests passed")
