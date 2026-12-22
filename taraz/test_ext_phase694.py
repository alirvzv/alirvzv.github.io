#!/usr/bin/env python3
"""Phase 694 tests: hyperparam. Exact-linear and separable data."""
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

# y = 2x+1 exactly: smallest lambda wins with ~0 CV error, and the
# huge lambda is visibly worse.
src = ("X = (1:20)'; [best, s, info] = hyperparam(X, 2*X + 1, "
       "'Lambdas', [100 1 0.01 0.0001], 'Seed', 1); ")
assert num(src + "x = best;") == 0.0001
assert num(src + "x = info.bestScore;") < 1e-6
scores = val(src + "x = s;", "x")
assert scores[0, 1] > scores[3, 1] + 1
# Two far-apart clusters: kNN accuracy 1 for small k.
src2 = ("X = [0 0; 0.1 0; 0 0.1; 0.1 0.1; 10 10; 10.1 10; "
        "10 10.1; 10.1 10.1]; y = [1;1;1;1;2;2;2;2]; "
        "[best, s, info] = hyperparam(X, y, 'Model', 'knn', "
        "'Ks', [1 3], 'Folds', 4, 'Seed', 1); ")
assert num(src2 + "x = info.bestScore;") == 1
assert num(src2 + "x = best;") in (1, 3)
# Random search runs and stays in range.
src3 = ("X = (1:30)'; [best, s] = hyperparam(X, 3*X, 'Search', "
        "'random', 'Trials', 12, 'Seed', 2); ")
assert 1e-6 <= num(src3 + "x = best;") <= 1e3
assert val(src3 + "x = s;", "x").shape == (12, 3)
expect_error("hyperparam([1;2;3], [1;2;3]);")
expect_error("hyperparam((1:10)', (1:10)', 'Model', 'svm');")
expect_error("hyperparam((1:10)', (1:10)', 'Lambdas', [-1 1]);")
print("phase 694 hyperparam: all tests passed")
