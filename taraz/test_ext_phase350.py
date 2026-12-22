#!/usr/bin/env python3
"""Phase 350 tests: fitcnb (Gaussian / multinomial / Bernoulli)."""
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


# Gaussian: means 1 and 9, equal variance and prior -> midpoint 1/2.
src = "mdl = fitcnb([0;1;2;8;9;10], [1;1;1;2;2;2]); "
assert abs(num(src + "[l, p] = predictNB(mdl, 5); x = p(1);")
           - 0.5) < 1e-9
assert num(src + "x = predictNB(mdl, 0);") == 1
assert num(src + "x = mdl.Mu(2);") == 9
assert abs(num(src + "x = mdl.Variance(1);") - 1.0) < 1e-6
# Multinomial hand computation. Class 1 counts total [3,1],
# class 2 total [1,3]; Alpha=1 -> theta1=[4/6,2/6], theta2=[2/6,4/6].
# Doc [2,0]: log-odds for class1 = 2*log(2) -> posterior 4/5.
srcm = ("mdl = fitcnb([2 0; 1 1; 0 2; 1 1], [1;1;2;2], "
        "'DistributionNames', 'multinomial'); ")
assert abs(num(srcm + "x = mdl.Theta(1,1);") - 4.0 / 6.0) < 1e-12
assert abs(num(srcm + "[l, p] = predictNB(mdl, [2 0]); x = p(1);")
           - 0.8) < 1e-12
assert num(srcm + "x = predictNB(mdl, [0 3]);") == 2
# Bernoulli hand computation: class1 rows [1 0],[1 1] -> theta with
# Alpha=1: [3/4, 1/2]; class2 [0 1],[0 0] -> [1/4, 1/2].
# x=[1 0]: joint1 ~ .5*.75*.5=.1875, joint2 ~ .5*.25*.5=.0625
# -> posterior class1 = 0.75.
srcb = ("mdl = fitcnb([1 0; 1 1; 0 1; 0 0], [1;1;2;2], "
        "'DistributionNames', 'bernoulli'); ")
assert abs(num(srcb + "x = mdl.Theta(1,1);") - 0.75) < 1e-12
assert abs(num(srcb + "[l, p] = predictNB(mdl, [1 0]); x = p(1);")
           - 0.75) < 1e-12
# mvmn alias and uniform prior.
srcu = ("mdl = fitcnb([1 0; 0 1; 0 1], [1;2;2], "
        "'DistributionNames', 'mvmn', 'Prior', 'uniform'); ")
assert abs(num(srcu + "x = mdl.Prior(1);") - 0.5) < 1e-12
expect_error("mdl = fitcnb([1 -1; 0 2], [1;2], "
             "'DistributionNames', 'multinomial');")
expect_error("mdl = fitcnb([1 2; 0 1], [1;2], "
             "'DistributionNames', 'bernoulli');")
expect_error("mdl = fitcnb([0;1], [1;1]);")
expect_error("mdl = fitcnb([0;1;8;9], [1;1;2;2], 'Alpha', 0);")
expect_error(srcm + "l = predictNB(mdl, [1 -1]);")
print("phase 350 fitcnb: all tests passed")
