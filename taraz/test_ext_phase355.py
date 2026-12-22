#!/usr/bin/env python3
"""Phase 355 tests: fitrlinear (SGD ridge/lasso, closed form)."""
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


# Exact line y = 2x + 1, closed form with Lambda=0, core predict.
src = ("mdl = fitrlinear([1;2;3;4], [3;5;7;9], 'Lambda', 0, "
       "'Solver', 'closedform'); ")
assert abs(num(src + "x = mdl.Coef;") - 2.0) < 1e-10
assert abs(num(src + "x = mdl.Bias;") - 1.0) < 1e-10
assert abs(num(src + "x = predict(mdl, 5);") - 11.0) < 1e-10
assert abs(num(src + "x = mdl.RSquared;") - 1.0) < 1e-10
# Closed-form ridge against an independent normal-equation solve
# on the standardised scale.
rng = np.random.default_rng(4)
X = rng.normal(size=(40, 3))
y = 1.5 + X @ np.array([2.0, -1.0, 0.5]) + rng.normal(0, 0.1, 40)
rows = "; ".join(" ".join(f"{v:.6f}" for v in r) for r in X)
yrows = "; ".join(f"{v:.6f}" for v in y)
lam = 0.05
srcr = (f"mdl = fitrlinear([{rows}], [{yrows}], 'Lambda', {lam}, "
        "'Solver', 'closedform'); ")
mu, sigma = X.mean(0), X.std(0, ddof=1)
Xs = (X - mu) / sigma
ys = (y - y.mean()) / y.std(ddof=1)
w = np.linalg.solve(Xs.T @ Xs / 40 + lam * np.eye(3),
                    Xs.T @ ys / 40)
coef_expected = w * y.std(ddof=1) / sigma
coef = val(srcr + "x = mdl.Coef;", "x").ravel()
assert np.allclose(coef, coef_expected, atol=1e-5), coef
# SGD converges near the closed form and is seed-reproducible.
srcs = (f"mdl = fitrlinear([{rows}], [{yrows}], 'Lambda', {lam}, "
        "'Epochs', 300, 'Seed', 7); ")
coef_sgd = val(srcs + "x = mdl.Coef;", "x").ravel()
assert np.allclose(coef_sgd, coef_expected, atol=0.05), coef_sgd
coef_sgd2 = val(srcs + "x = mdl.Coef;", "x").ravel()
assert np.array_equal(coef_sgd, coef_sgd2)
loss = val(srcs + "x = mdl.LossHistory;", "x").ravel()
assert loss[-1] < loss[0]
# Lasso with a large penalty kills a pure-noise predictor.
Xn = np.column_stack([X[:, 0], rng.normal(size=40)])
yn = 3.0 * X[:, 0] + rng.normal(0, 0.05, 40)
rowsn = "; ".join(" ".join(f"{v:.6f}" for v in r) for r in Xn)
yrowsn = "; ".join(f"{v:.6f}" for v in yn)
srcl = (f"mdl = fitrlinear([{rowsn}], [{yrowsn}], "
        "'Regularization', 'lasso', 'Lambda', 0.05, "
        "'Epochs', 300, 'Seed', 1); ")
coef_l = val(srcl + "x = mdl.Coef;", "x").ravel()
assert abs(coef_l[0] - 3.0) < 0.3
assert abs(coef_l[1]) < 0.05, coef_l
expect_error("mdl = fitrlinear([1;2;3], [1;2;3], 'Lambda', -1);")
expect_error("mdl = fitrlinear([1;2;3], [1;2;3], "
             "'Regularization', 'lasso', 'Solver', 'closedform');")
expect_error("mdl = fitrlinear([1 5;2 5;3 5], [1;2;3]);")
expect_error("mdl = fitrlinear([1;2;3], [1;2]);")
print("phase 355 fitrlinear: all tests passed")
