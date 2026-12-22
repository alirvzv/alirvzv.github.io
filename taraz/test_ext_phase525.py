#!/usr/bin/env python3
"""Phase 525 tests: robustparam. Hand-computed / reference values."""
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

# mean=10+2x1+0.5x1^2, logvar=x1, target=10. Brute-force scan of
# MSE=exp(x1)+(2x1+0.5x1^2)^2 gives min 0.94111 at x1=-0.1215.
src = "[x, info] = robustparam([10 2 0 0.5 0 0], [0 1 0 0 0 0], 10); "
xo = val(src + "x = x;", "x")
assert abs(xo[0, 0] - (-0.1215)) < 0.01
assert abs(xo[0, 1]) < 0.01
assert abs(num(src + "x = info.mseAtOpt;") - 0.94111) < 1e-3
# MSE decomposition: var + bias^2.
mu = num(src + "x = info.meanAtOpt;")
var = num(src + "x = info.varAtOpt;")
assert abs(var + (mu - 10) ** 2 - num(src + "x = info.mseAtOpt;")) < 1e-9
assert abs(var - math.exp(xo[0, 0])) < 1e-6
# Min variance at x1=-1: exp(-1)=0.3679, mean there 10-2+0.5=8.5.
assert abs(num(src + "x = info.minVar;") - math.exp(-1)) < 1e-3
assert abs(num(src + "x = info.meanAtMinVar;") - 8.5) < 0.05
# Pareto: heavier penalty -> mean closer to target, variance larger.
par = val(src + "x = info.pareto;", "x")
assert abs(par[-1, 1] - 10) < abs(par[0, 1] - 10)
assert par[-1, 2] > par[0, 2]
# Zero-variance-gradient case: optimum sits exactly on target.
src2 = "[x, info] = robustparam([0 1 0 0 0 0], [0 0 0 0 0 0], 0.3); "
assert abs(num(src2 + "x = info.meanAtOpt;") - 0.3) < 1e-4
expect_error("[x, i] = robustparam([1 2 3 4], [1 2 3 4], 0);")
expect_error("[x, i] = robustparam([1 2], [1 2 3], 0);")
print("phase 525 robustparam: all tests passed")
