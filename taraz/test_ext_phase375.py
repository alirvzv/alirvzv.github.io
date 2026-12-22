#!/usr/bin/env python3
"""Phase 375 tests: ddesd. Exact piecewise / series solutions."""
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

# Constant delay through the state-dependent interface:
# y'=-y(t-1), history 1: y=1-t on [0,1], y(2)=-1/2.
src = "[t, y] = ddesd(@(t,y,Z) -Z(:,1), @(t,y) 1, 1, [0 1 2]," \
      " 'RelTol', 1e-10, 'AbsTol', 1e-12); "
y = val(src, "y").ravel()
assert abs(y[1]) < 1e-8
assert abs(y[2] + 0.5) < 1e-8
# Pantograph y'=-y(t/2) (delay t/2, vanishing at 0), y(0)=1.
# Series y=sum (-1)^n t^n/(n! 2^(n(n-1)/2)).
exact = sum((-1) ** k / (math.factorial(k) * 2 ** (k * (k - 1) / 2))
            for k in range(30))
src2 = "[t, y] = ddesd(@(t,y,Z) -Z(:,1), @(t,y) t/2, 1, [0 1]," \
       " 'RelTol', 1e-10, 'AbsTol', 1e-12); "
assert abs(val(src2, "y")[-1, 0] - exact) < 1e-7
# Two delays: y'=-0.5 y(t-1)-0.5 y(t-2), history 1 => y=1-t on [0,1].
src3 = "[t, y] = ddesd(@(t,y,Z) -0.5*Z(:,1)-0.5*Z(:,2)," \
       " @(t,y) [1 2], 1, [0 1], 'RelTol', 1e-10); "
assert abs(val(src3, "y")[-1, 0]) < 1e-8
# Delayed logistic settles at carrying capacity K=2.
src4 = "[t, y] = ddesd(@(t,y,Z) 0.5*y*(1-Z(:,1)/2), @(t,y) 1," \
       " 0.5, [0 30], 'RelTol', 1e-8); "
assert abs(val(src4, "y")[-1, 0] - 2) < 0.05
# History as a handle: y'=y(t-1), history exp(t) => y=exp(t) solves
# it only if... y'=exp(t), y(t-1)=exp(t-1): no. Use y'=exp(1)*Z.
src5 = "[t, y] = ddesd(@(t,y,Z) exp(1)*Z(:,1), @(t,y) 1," \
       " @(t) exp(t), [0 1], 'RelTol', 1e-10, 'AbsTol', 1e-12); "
assert abs(val(src5, "y")[-1, 0] - math.e) < 1e-7
expect_error("[t,y] = ddesd(@(t,y,Z) -Z(:,1), @(t,y) -1, 1, [0 1]);")
expect_error("[t,y] = ddesd(@(t,y,Z) -Z(:,1), @(t,y) 1, 1, [1 0]);")
print("phase 375 ddesd: all tests passed")
