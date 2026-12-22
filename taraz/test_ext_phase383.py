#!/usr/bin/env python3
"""Phase 383 tests: heat2d. Exact eigenfunction decay."""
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

# Eigenfunction sin(pi x) sin(pi y), alpha=0.1:
# amplitude exp(-2 pi^2 alpha t) at t=0.1.
src = "[x, y, U, info] = heat2d(0.1, [0 1], [0 1], 41, 41, 0.1," \
      " 0.001, @(x,y) sin(pi*x)*sin(pi*y)); "
amp = math.exp(-2 * math.pi ** 2 * 0.1 * 0.1)
assert abs(num(src + "x = info.maxU;") - amp) < 3e-3
u = val(src, "U")
assert abs(u[20, 20] - amp) < 3e-3
assert abs(u[0, 20]) < 1e-12
# Insulated box relaxes to the mean; extremes move toward 1.
src2 = "[x, y, U, info] = heat2d(0.1, [0 1], [0 1], 31, 31, 2," \
       " 0.005, @(x,y) 1 + 0.5*cos(pi*x)*cos(pi*y), 'BC'," \
       " 'neumann'); "
assert abs(num(src2 + "x = info.maxU;") - 1) < 0.05
assert abs(num(src2 + "x = info.minU;") - 1) < 0.05
# Steady manufactured state with source 2 pi^2 sin(pi x) sin(pi y)
# and alpha=1 stays put.
src3 = "[x, y, U, info] = heat2d(1, [0 1], [0 1], 41, 41, 0.05," \
       " 0.001, @(x,y) sin(pi*x)*sin(pi*y), 'Source'," \
       " @(x,y,t) 2*pi^2*sin(pi*x)*sin(pi*y)); "
assert abs(num(src3 + "x = info.maxU;") - 1) < 0.01
# Hot boundary, cold start: maximum principle, interior warms.
src4 = "[x, y, U, info] = heat2d(0.1, [0 1], [0 1], 21, 21, 1," \
       " 0.005, @(x,y) 0, 'BC', 1); "
assert num(src4 + "x = info.maxU;") <= 1 + 1e-12
assert val(src4, "U")[10, 10] > 0.1
expect_error("[x,y,U] = heat2d(-0.1, [0 1], [0 1], 11, 11, 0.1,"
             " 0.01, @(x,y) 0);")
expect_error("[x,y,U] = heat2d(0.1, [0 1], [0 1], 2, 11, 0.1,"
             " 0.01, @(x,y) 0);")
print("phase 383 heat2d: all tests passed")
