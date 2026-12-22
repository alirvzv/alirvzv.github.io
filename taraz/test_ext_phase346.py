#!/usr/bin/env python3
"""Phase 346 tests: fitcdiscr (fitctree already in core)."""
import numpy as np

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


# LDA 1-D: classes {0,1,2} mean 1 and {8,9,10} mean 9, pooled var 1,
# equal priors -> boundary at 5, posterior exactly 1/2 there.
src = "mdl = fitcdiscr([0;1;2;8;9;10], [1;1;1;2;2;2]); "
assert num(src + "[l, p] = predictDiscr(mdl, 5); x = p(1);") == 0.5
assert num(src + "[l, p] = predictDiscr(mdl, 5); x = p(2);") == 0.5
assert num(src + "x = predictDiscr(mdl, 0);") == 1
assert num(src + "x = predictDiscr(mdl, 10);") == 2
# Posterior at x=1: log-odds = ((1-9)^2-(1-1)^2)/2 = 32.
p1 = num(src + "[l, p] = predictDiscr(mdl, 1); x = p(1);")
assert abs(p1 - 1.0 / (1.0 + np.exp(-32.0))) < 1e-12
# Mu / Prior fields.
assert num(src + "x = mdl.Mu(2);") == 9
assert num(src + "x = mdl.Prior(1);") == 0.5
# QDA: class 1 tight {0,0.1,-0.1}, class 2 wide {5,7,3}; far point
# belongs to the wide class under QDA but to neither mean under LDA
# boundary logic -- at x=20 QDA picks class 2 with prob ~1.
srcq = ("mdl = fitcdiscr([0;0.1;-0.1;5;7;3], [1;1;1;2;2;2], "
        "'DiscrimType', 'quadratic'); ")
assert num(srcq + "x = predictDiscr(mdl, 20);") == 2
assert num(srcq + "x = predictDiscr(mdl, 0);") == 1
# Diagonal + cell labels.
srcc = ("mdl = fitcdiscr([0 0; 0 1; 1 0; 9 9; 9 8; 8 9], "
        "{'a';'a';'a';'b';'b';'b'}, 'DiscrimType', 'diaglinear'); "
        "l = predictDiscr(mdl, [9 9]); ")
assert val(srcc + "x = l;", "x").data[0][0] == "b"
# Gamma=1 makes Sigma diagonal.
srcg = ("mdl = fitcdiscr([0 0; 1 2; 2 1; 8 8; 9 10; 10 9], "
        "[1;1;1;2;2;2], 'Gamma', 1); S = mdl.Sigma{1}; ")
assert abs(num(srcg + "x = S(1,2);")) < 1e-12
# Singular covariance: strict linear refuses, pseudo accepts.
Xsing = "[0 0; 1 1; 2 2; 8 8; 9 9; 10 10]"
expect_error(f"mdl = fitcdiscr({Xsing}, [1;1;1;2;2;2]);")
srcp = (f"mdl = fitcdiscr({Xsing}, [1;1;1;2;2;2], "
        "'DiscrimType', 'pseudolinear'); ")
assert num(srcp + "x = predictDiscr(mdl, [9 9]);") == 2
# Prior vector shifts the boundary toward the rare class.
srcpr = ("mdl = fitcdiscr([0;1;2;8;9;10], [1;1;1;2;2;2], "
         "'Prior', [0.99 0.01]); ")
assert num(srcpr + "x = predictDiscr(mdl, 5);") == 1
expect_error("mdl = fitcdiscr([0;1], [1;1]);")
expect_error("mdl = fitcdiscr([0;1;8;9], [1;1;2;2], 'Gamma', 2);")
expect_error("mdl = fitcdiscr([0;1;8;9], [1;1;2;2], "
             "'DiscrimType', 'cubic');")
expect_error("mdl = fitcdiscr([0;1;8;9], [1;1;2]);")
expect_error(src + "l = predictDiscr(mdl, [1 2; 3 4]);")
expect_error("l = predictDiscr(3, 1);")
print("phase 346 fitcdiscr: all tests passed")
