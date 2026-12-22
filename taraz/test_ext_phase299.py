#!/usr/bin/env python3
"""Phase 299 tests: crossval.

Independent references: exact linear data gives ~0 MSE; leave-one-out
MSE equals the PRESS statistic from the hat matrix; ridge with huge
lambda predicts the mean; logistic on separable-ish data gives high
AUC/accuracy; fold sizes and seed reproducibility.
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


rng = np.random.default_rng(31)
n = 120
X = rng.normal(size=(n, 3))
y_exact = 2.0 + X @ np.array([1.0, -2.0, 0.5])
src = f"[mse, info] = crossval({lit(X)}, {lit(y_exact)}, 'KFold', 5); "
assert num(src + "x = mse;") < 1e-20
assert abs(num(src + "x = info.r2;") - 1.0) < 1e-10

y = y_exact + rng.normal(0, 0.7, n)
# Leave-one-out = PRESS / n from the hat matrix (with intercept).
Xd = np.c_[np.ones(n), X]
H = Xd @ np.linalg.inv(Xd.T @ Xd) @ Xd.T
beta = np.linalg.lstsq(Xd, y, rcond=None)[0]
resid = y - Xd @ beta
press = np.sum((resid / (1 - np.diag(H))) ** 2) / n
src_loo = (f"[mse, info] = crossval({lit(X)}, {lit(y)}, "
           f"'KFold', {n}, 'Seed', 1); ")
assert abs(num(src_loo + "x = mse;") - press) < 1e-8, \
    (num(src_loo + "x = mse;"), press)
oof = val(src_loo + "x = info.oofPredictions;").ravel()
assert np.allclose(oof, y - resid / (1 - np.diag(H)), atol=1e-8)

# 5-fold: sizes sum to n, fold MSEs consistent with pooled MSE.
src5 = f"[mse, info] = crossval({lit(X)}, {lit(y)}, 'KFold', 5, 'Seed', 2); "
sizes = val(src5 + "x = info.foldSizes;").ravel()
assert sizes.sum() == n and np.all(sizes == 24)
fold_mse = val(src5 + "x = info.foldMSE;").ravel()
assert abs(np.average(fold_mse, weights=sizes)
           - num(src5 + "x = mse;")) < 1e-12
assert abs(num(src5 + "x = info.rmse;")
           - np.sqrt(num(src5 + "x = mse;"))) < 1e-12
# CV MSE exceeds in-sample MSE (optimism) on noisy data.
assert num(src5 + "x = mse;") > np.mean(resid**2)
# Seed reproducibility of fold assignment.
fid_a = val(src5 + "x = info.foldId;").ravel()
fid_b = val(f"[mse, info] = crossval({lit(X)}, {lit(y)}, 'KFold', 5, "
            "'Seed', 2); x = info.foldId;").ravel()
assert np.array_equal(fid_a, fid_b)

# Ridge with enormous lambda -> predict training mean; MSE near var(y).
src_r = (f"[mse, info] = crossval({lit(X)}, {lit(y)}, 'Model', "
         "'ridge', 'Lambda', 1e9, 'KFold', 5); ")
assert abs(num(src_r + "x = mse;") - y.var(ddof=0)) \
    < 0.05 * y.var(ddof=0)
# Sensible ridge beats huge-lambda ridge.
src_r2 = (f"[mse, info] = crossval({lit(X)}, {lit(y)}, 'Model', "
          "'ridge', 'Lambda', 0.1, 'KFold', 5); ")
assert num(src_r2 + "x = mse;") < num(src_r + "x = mse;")

# Logistic: strong signal.
xb = rng.normal(size=(300, 2))
pb = 1 / (1 + np.exp(-(2 * xb[:, 0] - xb[:, 1])))
yb = (rng.random(300) < pb).astype(float)
src_l = (f"[mse, info] = crossval({lit(xb)}, {lit(yb)}, 'Model', "
         "'logistic', 'KFold', 5, 'Seed', 4); ")
assert num(src_l + "x = info.auc;") > 0.85
assert num(src_l + "x = info.accuracy;") > 0.75
assert 0 < num(src_l + "x = info.logloss;") < 0.7
assert 0 <= num(src_l + "x = mse;") <= 0.25   # Brier score
oof_l = val(src_l + "x = info.oofPredictions;").ravel()
assert np.all((oof_l >= 0) & (oof_l <= 1))

expect_error(f"[m, i] = crossval({lit(X)}, {lit(y)}, 'KFold', 1);")
expect_error(f"[m, i] = crossval({lit(X)}, {lit(y)}, 'KFold', 999);")
expect_error(f"[m, i] = crossval({lit(X)}, {lit(y)}, "
             "'Model', 'logistic');")          # y not 0/1
expect_error(f"[m, i] = crossval({lit(X)}, {lit(y)}, 'Model', 'x');")
print("phase 299 crossval: all tests passed")
