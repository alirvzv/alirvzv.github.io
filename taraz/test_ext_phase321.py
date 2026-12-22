#!/usr/bin/env python3
"""Phase 321 tests: delayinspect vs independent grid minimisation."""
import math

from mr import run_source, EvalError


def val(src, var):
    return run_source(src).env[var]


def expect_error(src):
    try:
        run_source(src)
    except EvalError:
        return
    raise AssertionError(f"expected EvalError: {src}")


def g(T, lam, d, ci, cr, cf):
    found = (d / T) * (1 - math.exp(-T / d))
    return ci / T + lam * cf * (1 - found) + lam * cr * found


# Independent fine grid over log T.
lam, d, ci, cr, cf = 0.5, 2.0, 10.0, 20.0, 200.0
grid = [math.exp(-6 + 0.001 * i) for i in range(14001)]
T_grid = min(grid, key=lambda T: g(T, lam, d, ci, cr, cf))
src = "[T, cost, info] = delayinspect(0.5, 2, 10, 20, 200); "
T = float(val(src + "x = T;", "x")[0, 0])
cost = float(val(src + "x = cost;", "x")[0, 0])
assert abs(T - T_grid) / T_grid < 0.01
assert abs(cost - g(T, lam, d, ci, cr, cf)) < 1e-9
assert cost <= g(T_grid, lam, d, ci, cr, cf) + 1e-9
assert cost < lam * cf  # inspection pays here
ff = float(val(src + "x = info.failFraction;", "x")[0, 0])
assert abs(ff - (1 - (d / T) * (1 - math.exp(-T / d)))) < 1e-12
# Expensive inspection never pays: T = Inf, cost = lambda*cf.
src2 = "[T, cost, info] = delayinspect(0.5, 2, 100000, 20, 200); "
assert math.isinf(float(val(src2 + "x = T;", "x")[0, 0]))
assert abs(float(val(src2 + "x = cost;", "x")[0, 0]) - 100) < 1e-9
# Free inspection: T = 0, cost = lambda*cr, no failures mature.
src3 = "[T, cost, info] = delayinspect(0.5, 2, 0, 20, 200); "
assert float(val(src3 + "x = T;", "x")[0, 0]) == 0
assert abs(float(val(src3 + "x = cost;", "x")[0, 0]) - 10) < 1e-12
assert float(val(src3 + "x = info.failFraction;", "x")[0, 0]) == 0
# Longer mean delay (more warning) -> inspection can be rarer
# and cheaper at the optimum.
src4 = "[T, cost] = delayinspect(0.5, 8, 10, 20, 200); "
assert float(val(src4 + "x = T;", "x")[0, 0]) > T
assert float(val(src4 + "x = cost;", "x")[0, 0]) < cost
expect_error("T = delayinspect(0.5, 2, 10, 200, 200);")
expect_error("T = delayinspect(0, 2, 10, 20, 200);")
expect_error("T = delayinspect(0.5, -2, 10, 20, 200);")
print("phase 321 delayinspect: all tests passed")
