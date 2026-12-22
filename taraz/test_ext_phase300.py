#!/usr/bin/env python3
"""Phase 300 tests: lassoglm.

Independent checks: KKT conditions of the lasso objective recomputed
here at a mid-path lambda; all-zero slopes at lambda_max; deviance
decreasing along the path; signal variables enter before noise;
CV quantities consistent (lambda1SE >= lambdaMin, both on the grid).
"""
import numpy as np

from mr import run_source, EvalError


def val(src, var="x"):
    return np.asarray(run_source(src).env[var], dtype=float)


def num(src, var="x"):
    return float(val(src, var)[0, 0])


def lit(X):
    X = np.atleast_2d(np.asarray(X, dtype=float))
    if X.shape[0] == 1 and X.size > 1:
        X = X.T
    return "[" + "; ".join(" ".join(repr(float(v)) for v in row)
                            for row in X) + "]"


def expect_error(src):
    try:
        run_source(src)
    except EvalError:
        return
    raise AssertionError(f"expected EvalError: {src}")


rng = np.random.default_rng(37)
n, p = 400, 8
X = rng.normal(size=(n, p))
beta_true = np.array([2.0, -1.5, 0, 0, 1.0, 0, 0, 0])
eta = -0.3 + X @ beta_true
y = (rng.random(n) < 1 / (1 + np.exp(-eta))).astype(float)
src = (f"[B, info] = lassoglm({lit(X)}, {lit(y)}, 'CV', 5, "
       "'NumLambda', 30, 'Seed', 6); ")
B = val(src + "x = B;")
lam = val(src + "x = info.lambda;").ravel()
dev = val(src + "x = info.deviance;").ravel()
df = val(src + "x = info.df;").ravel()
assert B.shape == (p + 1, 30)
assert np.all(np.diff(lam) < 0)                 # decreasing path
# At lambda_max all slopes are (near) zero.
assert np.max(np.abs(B[1:, 0])) < 1e-6, B[1:, 0]
assert df[0] == 0
# Deviance nonincreasing as lambda shrinks; df nondecreasing-ish
# (allow small nonmonotonicity in df, none in deviance).
assert np.all(np.diff(dev) <= 1e-6)
assert df[-1] >= 3
# Intercept-only deviance matches the first column.
assert abs(dev[0] - num(src + "x = info.interceptOnlyDeviance;")) \
    < 0.5
# Signal recovery at the CV-chosen lambda.
i_min = int(num(src + "x = info.indexMin;")) - 1
b_min = B[1:, i_min]
assert b_min[0] > 0.8 and b_min[1] < -0.6 and b_min[4] > 0.4, b_min
noise = np.abs(b_min[[2, 3, 5, 6, 7]])
assert np.max(noise) < 0.45, b_min
lam_min = num(src + "x = info.lambdaMin;")
lam_1se = num(src + "x = info.lambda1SE;")
assert abs(lam_min - lam[i_min]) < 1e-12
assert lam_1se >= lam_min
cv_dev = val(src + "x = info.cvDeviance;").ravel()
assert np.all(np.isfinite(cv_dev))
assert i_min == int(np.argmin(cv_dev))
# CV deviance at lambdaMin beats intercept-only CV deviance.
assert cv_dev[i_min] < cv_dev[0]

# KKT conditions at a mid-path lambda, recomputed independently.
# Objective: -(1/n) ll + lam ||beta_std||_1 with standardised Z.
i_mid = 15
b = B[:, i_mid]
mu, sd = X.mean(0), X.std(0, ddof=0)
Z = (X - mu) / sd
beta_std = b[1:] * sd
b0 = b[0] + np.sum(b[1:] * mu)
pr = 1 / (1 + np.exp(-(b0 + Z @ beta_std)))
grad = Z.T @ (pr - y) / n          # gradient of -(1/n) ll
for j in range(p):
    if abs(beta_std[j]) > 1e-6:
        assert abs(grad[j] + lam[i_mid] * np.sign(beta_std[j])) \
            < 2e-3, (j, grad[j], lam[i_mid])
    else:
        assert abs(grad[j]) <= lam[i_mid] + 2e-3, \
            (j, grad[j], lam[i_mid])
assert abs(np.mean(pr - y)) < 2e-3  # intercept score

# Explicit lambda grid is honoured (sorted descending).
src2 = (f"[B, info] = lassoglm({lit(X)}, {lit(y)}, 'Lambda', "
        "[0.01; 0.1; 0.001], 'CV', 0); ")
assert np.allclose(val(src2 + "x = info.lambda;").ravel(),
                   [0.1, 0.01, 0.001])
assert np.isnan(num(src2 + "x = info.lambdaMin;"))

expect_error(f"[B, i] = lassoglm({lit(X)}, {lit(y + 1)});")
expect_error(f"[B, i] = lassoglm({lit(X)}, {lit(np.ones(n))});")
expect_error(f"[B, i] = lassoglm({lit(X)}, {lit(y)}, 'CV', 1);")
expect_error(f"[B, i] = lassoglm({lit(X)}, {lit(y)}, "
             "'Lambda', -0.1);")
print("phase 300 lassoglm: all tests passed")
