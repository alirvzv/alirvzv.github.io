#!/usr/bin/env python3
"""Phase 358 tests: confusionmat."""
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


# Hand example: true 1x3, 2x3; C = [[2,1],[1,2]].
src = ("[C, order, info] = confusionmat([1;1;1;2;2;2], "
       "[1;1;2;1;2;2]); ")
C = val(src + "x = C;", "x")
assert np.array_equal(C, [[2, 1], [1, 2]])
assert abs(num(src + "x = info.Accuracy;") - 4 / 6) < 1e-12
assert abs(num(src + "x = info.Precision(1);") - 2 / 3) < 1e-12
assert abs(num(src + "x = info.Recall(2);") - 2 / 3) < 1e-12
assert abs(num(src + "x = info.F1(1);") - 2 / 3) < 1e-12
# Kappa: p_o=2/3, p_e=(3*3+3*3)/36=1/2 -> kappa=1/3. MCC=1/3 too.
assert abs(num(src + "x = info.CohenKappa;") - 1 / 3) < 1e-12
assert abs(num(src + "x = info.MatthewsCorrelation;")
           - 1 / 3) < 1e-12
# Perfect prediction.
srcp = "[C, o, info] = confusionmat([1;2;3;1], [1;2;3;1]); "
assert num(srcp + "x = info.Accuracy;") == 1
assert num(srcp + "x = info.MacroF1;") == 1
assert abs(num(srcp + "x = info.CohenKappa;") - 1) < 1e-12
# Asymmetric: class 2 never predicted -> precision 0, recall 0.
srca = ("[C, o, info] = confusionmat([1;1;2;2], [1;1;1;1]); ")
assert num(srca + "x = info.Precision(2);") == 0
assert num(srca + "x = info.Recall(2);") == 0
assert abs(num(srca + "x = info.BalancedAccuracy;") - 0.5) < 1e-12
# Cell labels and explicit order.
srcc = ("[C, o, info] = confusionmat({'a';'b';'b'}, "
        "{'a';'a';'b'}, 'Order', {'b';'a'}); ")
Cc = val(srcc + "x = C;", "x")
assert np.array_equal(Cc, [[1, 1], [0, 1]])
# Class present only in predictions still gets a row/column.
srcu = "[C, o, info] = confusionmat([1;1], [1;2]); "
assert val(srcu + "x = C;", "x").shape == (2, 2)
expect_error("C = confusionmat([1;2], [1]);")
expect_error("C = confusionmat([1;2], {'a';'b'});")
expect_error("C = confusionmat([1;2], [1;2], 'Order', [1;3]);")
print("phase 358 confusionmat: all tests passed")
