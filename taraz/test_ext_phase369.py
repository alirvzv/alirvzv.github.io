#!/usr/bin/env python3
"""Phase 369 tests: closed-form 2-asset portfolios."""
import math

from mr import run_source, EvalError


def num(src):
    return float(run_source(src).env["x"][0, 0])


def expect_error(src):
    try:
        run_source(src)
    except EvalError:
        return
    raise AssertionError(f"expected EvalError: {src}")

# Sigma=diag(.04,.09): minvar w1=(1/.04)/(1/.04+1/.09)=25/36.111=0.6923
src = "[w,s] = minvar(diag([0.04 0.09])); "
assert abs(num(src + "x=w(1);") - 25 / (25 + 100 / 9)) < 1e-6
assert abs(num(src + "x=sum(w);") - 1) < 1e-9
# risk = sqrt(.6923^2*.04 + .3077^2*.09) = sqrt(0.02769) = 0.16641
w1 = 25 / (25 + 100 / 9)
assert abs(num(src + "x=s;")
           - math.sqrt(w1 ** 2 * .04 + (1 - w1) ** 2 * .09)) < 1e-6
# tangency mu=[.1,.2] rf=0: w prop Sigma^-1 mu = [2.5, 2.222] -> .5294
src = "[w,r,s] = maxsharpe([0.1;0.2], diag([0.04 0.09])); "
assert abs(num(src + "x=w(1);") - 2.5 / (2.5 + 20 / 9)) < 1e-5
assert abs(num(src + "x=r;")
           - (0.1 * 2.5 + 0.2 * 20 / 9) / (2.5 + 20 / 9)) < 1e-5
# Sharpe beats each single asset: .1/.2=.5, .2/.3=.667
assert num(src + "x=r/s;") > 0.667
# risk parity diag sigma .2,.3: w prop 1/sigma -> [0.6, 0.4], rc equal
src = "[w,rc] = riskparity(diag([0.04 0.09])); "
assert abs(num(src + "x=w(1);") - 0.6) < 1e-6
assert abs(num(src + "x=rc(1);") - 0.5) < 1e-6
assert abs(num(src + "x=rc(2);") - 0.5) < 1e-6
# correlated 3-asset: weights valid, rc equal
src = ("S=[0.04 0.01 0;0.01 0.09 0.02;0 0.02 0.16]; "
       "[w,rc]=riskparity(S); ")
assert abs(num(src + "x=sum(w);") - 1) < 1e-9
assert num(src + "x=min(w);") > 0
assert num(src + "x=max(rc)-min(rc);") < 1e-5
expect_error("[w,s] = minvar([0.04 0.05; 0.01 0.09]);")   # asymmetric
expect_error("[w,s] = minvar(diag([-0.04 0.09]));")      # negative var
expect_error("[w,r,s] = maxsharpe([0.01;0.02], diag([0.04 0.09]), 0.05);")
expect_error("[w,r,s] = maxsharpe([0.1;0.2;0.3], diag([0.04 0.09]));")
print("phase 369 maxsharpe/minvar/riskparity: all tests passed")
