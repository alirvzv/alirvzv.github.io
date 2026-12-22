#!/usr/bin/env python3
"""Phase 359 tests: perfcurve (ROC / AUC)."""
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


# Mann-Whitney by hand: pos scores .9,.7 vs neg .8,.6 ->
# wins 2 + 1 = 3 of 4 pairs -> AUC 0.75.
src = "[X, Y, T, AUC, OPT, info] = perfcurve([2;2;1;1], " \
      "[0.9;0.7;0.8;0.6], 2); "
assert abs(num(src + "x = AUC;") - 0.75) < 1e-12
X = val(src + "x = X;", "x").ravel()
Y = val(src + "x = Y;", "x").ravel()
assert X[0] == 0 and Y[0] == 0 and X[-1] == 1 and Y[-1] == 1
assert np.all(np.diff(X) >= 0) and np.all(np.diff(Y) >= 0)
# Ties: pos [.5], neg [.5,.1] -> (0.5 + 1)/2 = 0.75.
srct = "[X, Y, T, AUC] = perfcurve([2;1;1], [0.5;0.5;0.1], 2); "
assert abs(num(srct + "x = AUC;") - 0.75) < 1e-12
# Perfect and reversed rankings.
srcp = "[X, Y, T, AUC, OPT, info] = perfcurve([1;1;2;2], " \
       "[0.1;0.2;0.8;0.9], 2); "
assert num(srcp + "x = AUC;") == 1
opt = val(srcp + "x = OPT;", "x")
assert np.array_equal(opt, [[0.0, 1.0]])
assert num(srcp + "x = info.Sensitivity;") == 1
assert num(srcp + "x = info.Specificity;") == 1
srcr = "[X, Y, T, AUC] = perfcurve([1;1;2;2], [0.9;0.8;0.2;0.1], 2); "
assert num(srcr + "x = AUC;") == 0
# All scores equal: diagonal, AUC 1/2.
srcd = "[X, Y, T, AUC] = perfcurve([1;1;2;2], [0.5;0.5;0.5;0.5], 2); "
assert abs(num(srcd + "x = AUC;") - 0.5) < 1e-12
# Text labels.
srcl = ("[X, Y, T, AUC] = perfcurve({'neg';'pos';'neg';'pos'}, "
        "[0.1;0.9;0.2;0.8], 'pos'); ")
assert num(srcl + "x = AUC;") == 1
expect_error("[X,Y,T,A] = perfcurve([1;1;1], [0.1;0.2;0.3], 1);")
expect_error("[X,Y,T,A] = perfcurve([1;2], [0.1;0.2], 3);")
expect_error("[X,Y,T,A] = perfcurve([1;2], [0.1], 2);")
expect_error("[X,Y,T,A] = perfcurve([1;2], [0.1;0.2]);")
print("phase 359 perfcurve: all tests passed")
