#!/usr/bin/env python3
"""Phase 356 tests: fitrtree."""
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


# Step function: one split at 5.5, exact predictions, R2 = 1.
src = ("mdl = fitrtree((1:10)', [0;0;0;0;0;10;10;10;10;10]); ")
assert num(src + "x = mdl.CutPoint(1);") == 5.5
assert num(src + "x = predictRTree(mdl, 3);") == 0
assert num(src + "x = predictRTree(mdl, 7);") == 10
assert num(src + "x = mdl.TrainingMSE;") == 0
assert num(src + "x = mdl.RSquared;") == 1
assert num(src + "x = mdl.NumLeaves;") == 2
assert num(src + "x = mdl.PredictorImportance(1);") == 1
# Importance: feature 1 drives y, feature 2 is noise.
srcn = ("mdl = fitrtree([0 0;0 1;0 0;0 1;0 0;0 1;"
        "5 0;5 1;5 0;5 1;5 0;5 1], "
        "[0;0;0;0;0;0;4;4;4;4;4;4], 'MinParentSize', 2); ")
assert num(srcn + "x = mdl.PredictorImportance(1);") == 1
assert num(srcn + "x = mdl.PredictorImportance(2);") == 0
# Pruning: huge Alpha collapses to the root mean (5).
srcp = ("mdl = fitrtree((1:10)', [0;0;0;0;0;10;10;10;10;10], "
        "'Alpha', 1000); ")
assert num(srcp + "x = mdl.NumLeaves;") == 1
assert num(srcp + "x = predictRTree(mdl, 3);") == 5
# Moderate Alpha keeps the perfect split (gain is large).
srcp2 = ("mdl = fitrtree((1:10)', [0;0;0;0;0;10;10;10;10;10], "
         "'Alpha', 1); ")
assert num(srcp2 + "x = mdl.NumLeaves;") == 2
# MinLeafSize prevents isolating a single outlier.
srco = ("mdl = fitrtree((1:10)', [0;0;0;0;0;0;0;0;0;100], "
        "'MinLeafSize', 5); ")
assert num(srco + "x = predictRTree(mdl, 10);") < 100
# MaxNumSplits = 0 is the root mean.
src0 = ("mdl = fitrtree((1:10)', [0;0;0;0;0;10;10;10;10;10], "
        "'MaxNumSplits', 0); ")
assert num(src0 + "x = predictRTree(mdl, 3);") == 5
expect_error("mdl = fitrtree([1;2;3], [1;2]);")
expect_error("mdl = fitrtree([1;2;3], [1;2;3], 'Alpha', -1);")
expect_error("mdl = fitrtree([1;2;3], [1;2;3], 'MinLeafSize', 0);")
expect_error(src + "yhat = predictRTree(mdl, [1 2; 3 4]);")
print("phase 356 fitrtree: all tests passed")
