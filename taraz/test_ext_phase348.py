#!/usr/bin/env python3
"""Phase 348 tests: fitcsvm (SMO, RBF, one-vs-one)."""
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


# 1-D hard margin: support vectors -1 and 1, w=1, b=0, width 2.
src = "mdl = fitcsvm([-2;-1;1;2], [1;1;2;2], 'BoxConstraint', 100); "
assert abs(num(src + "x = mdl.Weights;") - 1.0) < 1e-3
assert abs(num(src + "x = mdl.MarginWidth;") - 2.0) < 1e-3
assert num(src + "x = mdl.NumSupportVectors;") == 2
assert abs(num(src + "[l, s] = predictSVM(mdl, 0); x = s(2);")) < 1e-3
assert abs(num(src + "[l, s] = predictSVM(mdl, 1); x = s(2);")
           - 1.0) < 1e-3
assert num(src + "x = predictSVM(mdl, -0.5);") == 1
assert num(src + "x = mdl.TrainingAccuracy;") == 1
# Posterior is a probability favouring the predicted class.
post = val(src + "[l, s, pp] = predictSVM(mdl, 2); x = pp;", "x")
assert abs(float(post.sum()) - 1.0) < 1e-9
assert float(post[0, 1]) > 0.5
# RBF on XOR corners (linearly inseparable).
Xx = "[0 0; 0 1; 1 0; 1 1]"
yx = "[1;2;2;1]"
srcr = (f"mdl = fitcsvm({Xx}, {yx}, 'KernelFunction', 'rbf', "
        "'KernelScale', 0.7, 'BoxConstraint', 10); ")
assert num(srcr + "x = mdl.TrainingAccuracy;") == 1
assert num(srcr + "x = predictSVM(mdl, [0 0]);") == 1
assert num(srcr + "x = predictSVM(mdl, [0 1]);") == 2
# Polynomial kernel also separates XOR.
srcp = (f"mdl = fitcsvm({Xx}, {yx}, 'KernelFunction', "
        "'polynomial', 'PolynomialOrder', 2, 'BoxConstraint', 10); ")
assert num(srcp + "x = mdl.TrainingAccuracy;") == 1
# Three clusters, one-vs-one.
X3 = "[0 0; 0 1; 1 0; 9 0; 9 1; 8 0; 0 9; 1 9; 0 8]"
y3 = "[1;1;1;2;2;2;3;3;3]"
src3 = f"mdl = fitcsvm({X3}, {y3}, 'KernelFunction', 'rbf'); "
assert num(src3 + "x = mdl.TrainingAccuracy;") == 1
assert num(src3 + "x = predictSVM(mdl, [9 0]);") == 2
assert num(src3 + "x = predictSVM(mdl, [0 9]);") == 3
# Soft margin: an outlier inside the other class is tolerated with
# small C; training accuracy < 1 but the bulk still separates.
srcs = ("mdl = fitcsvm([-3;-2;-1;1;2;3;-2.5], [1;1;1;2;2;2;2], "
        "'BoxConstraint', 0.1); ")
assert num(srcs + "x = predictSVM(mdl, 3);") == 2
assert num(srcs + "x = predictSVM(mdl, -3);") == 1
expect_error("mdl = fitcsvm([0;1], [1;1]);")
expect_error("mdl = fitcsvm([0;1;2;3], [1;1;2;2], "
             "'BoxConstraint', 0);")
expect_error("mdl = fitcsvm([0;1;2;3], [1;1;2;2], "
             "'KernelFunction', 'sigmoid');")
expect_error("mdl = fitcsvm([0;1;2;3], [1;1;2;2], "
             "'PolynomialOrder', 2);")
expect_error(src + "l = predictSVM(mdl, [1 2; 3 4]);")
print("phase 348 fitcsvm: all tests passed")
