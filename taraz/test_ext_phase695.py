#!/usr/bin/env python3
"""Phase 695 tests: automl. Separable classes, exact linear law."""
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

# Deterministic two-cluster data built without randn.
src = ("X = [(1:20)'/10, (1:20)'/10; 10 + (1:20)'/10, "
       "10 + (1:20)'/10]; y = [ones(20,1); 2*ones(20,1)]; "
       "[pred, info] = automl(X, y, 'TestX', [0 0; 12 12], "
       "'Seed', 1); ")
pred = val(src + "x = pred;", "x").ravel()
assert list(pred) == [1, 2], pred
assert num(src + "x = info.bestScore;") > 0.95
names = val(src + "x = info.modelNames;", "x")
assert names.shape == (5, 1)
# Regression: y = 2*x1 - x2 exactly; prediction at (3,1) is 5.
src2 = ("x1 = (1:30)'; x2 = mod((1:30)', 7); X = [x1, x2]; "
        "y = 2*x1 - x2; [pred, info] = automl(X, y, 'TestX', [3 1], "
        "'Seed', 1); ")
assert abs(num(src2 + "x = pred;") - 5) < 0.5
assert num(src2 + "x = info.bestScore;") > -0.5
expect_error("automl([1 2; 3 4], [1; 2]);")
expect_error("automl(ones(20,2), ones(20,1), 'Task', 'cluster');")
print("phase 695 automl: all tests passed")
