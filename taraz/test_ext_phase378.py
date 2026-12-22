#!/usr/bin/env python3
"""Phase 378 tests: sde. Exact GBM/OU moments, seed reproducibility."""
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

# GBM dY=0.1Y dt+0.2Y dW: mean exp(0.1), var exp(0.2)(exp(0.04)-1).
src = "[t, Y, info] = sde(@(t,y) 0.1*y, @(t,y) 0.2*y, [0 1], 1," \
      " 0.002, 'Paths', 2000, 'Seed', 42); "
mean = num(src + "x = info.mean;")
var = num(src + "x = info.var;")
assert abs(mean - math.exp(0.1)) < 0.03
assert abs(var - math.exp(0.2) * (math.exp(0.04) - 1)) < 0.02
assert val(src, "Y").shape == (501, 2000)
# Same seed reproduces exactly; different seed differs.
mean2 = num(src + "x = info.mean;")
assert mean2 == mean
srcb = "[t, Y, info] = sde(@(t,y) 0.1*y, @(t,y) 0.2*y, [0 1], 1," \
       " 0.002, 'Paths', 2000, 'Seed', 7); x = info.mean; "
assert num(srcb) != mean
# Zero diffusion recovers the ODE (Euler on exp decay).
src2 = "[t, Y] = sde(@(t,y) -y, @(t,y) 0, [0 1], 1, 0.001," \
       " 'Paths', 3, 'Seed', 1); "
assert abs(val(src2, "Y")[-1, 0] - math.exp(-1)) < 1e-3
# Ornstein-Uhlenbeck stationary variance sigma^2/(2 theta)=0.0625.
src3 = "[t, Y, info] = sde(@(t,y) -2*y, @(t,y) 0.5, [0 5], 0," \
       " 0.005, 'Paths', 2000, 'Seed', 3, 'Method', 'euler'); "
assert abs(num(src3 + "x = info.mean;")) < 0.03
assert abs(num(src3 + "x = info.var;") - 0.0625) < 0.015
# Vector state with diagonal noise runs and stays finite.
src4 = "[t, Y, info] = sde(@(t,y) [-y(1); -2*y(2)]," \
       " @(t,y) [0.1; 0.1], [0 1], [1; 1], 0.01, 'Paths', 50," \
       " 'Seed', 5); "
assert val(src4, "Y").shape == (101, 50, 2)
expect_error("[t,Y] = sde(@(t,y) y, @(t,y) y, [0 1], 1, -0.1);")
expect_error("[t,Y] = sde(@(t,y) y, @(t,y) y, [0 1], 1, 0.1,"
             " 'Method', 'rk4');")
print("phase 378 sde: all tests passed")
