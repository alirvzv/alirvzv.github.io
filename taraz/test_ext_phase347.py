#!/usr/bin/env python3
"""Phase 347 tests: fitcensemble (Bag + AdaBoostM1)."""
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


# Two far-apart clusters: forest must separate perfectly, OOB small.
X = "[0 0; 1 0; 0 1; 1 1; 9 9; 8 9; 9 8; 8 8]"
y = "[1;1;1;1;2;2;2;2]"
src = (f"mdl = fitcensemble({X}, {y}, 'NumLearningCycles', 60, "
       "'Seed', 3); ")
assert num(src + "x = mdl.ResubstitutionLoss;") == 0
assert num(src + "x = mdl.OOBError;") == 0
assert num(src + "x = predictEnsemble(mdl, [0 0]);") == 1
assert num(src + "x = predictEnsemble(mdl, [9 9]);") == 2
s = val(src + "[l, sc] = predictEnsemble(mdl, [9 9]); x = sc;", "x")
assert abs(float(s.sum()) - 1.0) < 1e-12 and float(s[0, 1]) > 0.9
# Importance: feature 1 decides, feature 2 is pure noise pattern.
Xn = "[0 0; 0 1; 0 0; 0 1; 0 0; 0 1; 5 0; 5 1; 5 0; 5 1; 5 0; 5 1]"
yn = "[1;1;1;1;1;1;2;2;2;2;2;2]"
srcn = (f"mdl = fitcensemble({Xn}, {yn}, 'NumLearningCycles', 40, "
        "'Seed', 1, 'NumPredictorsToSample', 'all'); ")
imp1 = num(srcn + "x = mdl.PredictorImportance(1);")
imp2 = num(srcn + "x = mdl.PredictorImportance(2);")
assert imp1 > 0.99 and imp2 < 0.01, (imp1, imp2)
# AdaBoost on XOR-like quadrants with depth-2 trees (3 splits).
Xx = "[0 0; 0 1; 1 0; 1 1; 0 0; 0 1; 1 0; 1 1; 0 0; 0 1; 1 0; 1 1]"
yx = "[1;2;2;1;1;2;2;1;1;2;2;1]"
srcb = (f"mdl = fitcensemble({Xx}, {yx}, 'Method', 'AdaBoostM1', "
        "'NumLearningCycles', 30, 'MaxNumSplits', 3, 'Seed', 0); ")
assert num(srcb + "x = mdl.ResubstitutionLoss;") == 0
assert num(srcb + "x = predictEnsemble(mdl, [0 0]);") == 1
assert num(srcb + "x = predictEnsemble(mdl, [0 1]);") == 2
# Seed reproducibility: identical importance for identical seed.
a1 = num(src + "x = mdl.PredictorImportance(1);")
a2 = num(src + "x = mdl.PredictorImportance(1);")
assert a1 == a2
expect_error(f"mdl = fitcensemble({X}, {y}, 'Method', 'RUSBoost');")
expect_error(f"mdl = fitcensemble({X}, {y}, 'NumLearningCycles', 0);")
expect_error(f"mdl = fitcensemble({X}, {y}, 'LearnRate', 0.5);")
expect_error("mdl = fitcensemble([0;1], [1;1]);")
expect_error(src + "l = predictEnsemble(mdl, [1 2 3]);")
print("phase 347 fitcensemble: all tests passed")
