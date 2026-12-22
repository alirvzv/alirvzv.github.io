#!/usr/bin/env python3
"""Phase 296 tests: varmodel.

Seeded VAR(1) with known A and Sigma: recovery, OLS normal equations
recomputed here, IRF(0) = chol(Sigma), FEVD rows sum to 100,
forecast recursion from the estimated A, stability flag.
"""
import numpy as np

from mr import run_source, EvalError


def val(src, var="x"):
    return np.asarray(run_source(src).env[var], dtype=float)


def num(src, var="x"):
    return float(val(src, var)[0, 0])


def lit(X):
    X = np.atleast_2d(np.asarray(X, dtype=float))
    return "[" + "; ".join(" ".join(repr(float(v)) for v in row)
                            for row in X) + "]"


def expect_error(src):
    try:
        run_source(src)
    except EvalError:
        return
    raise AssertionError(f"expected EvalError: {src}")


rng = np.random.default_rng(17)
A_true = np.array([[0.6, 0.2], [-0.1, 0.5]])
c_true = np.array([0.5, -0.3])
Sigma_true = np.array([[0.4, 0.1], [0.1, 0.3]])
T = 800
Y = np.zeros((T, 2))
for t in range(1, T):
    Y[t] = c_true + A_true @ Y[t - 1] + rng.multivariate_normal(
        [0, 0], Sigma_true)
src = f"[coef, Sigma, info] = varmodel({lit(Y)}, 1, 'Horizon', 8); "
A_hat = val(src + "x = info.A(:, :, 1);")
assert np.allclose(A_hat, A_true, atol=0.08), A_hat
assert np.allclose(val(src + "x = info.intercept;").ravel(),
                   c_true, atol=0.15)
Sigma = val(src + "x = Sigma;")
assert np.allclose(Sigma, Sigma_true, atol=0.08)
assert num(src + "x = info.stable;") == 1
assert num(src + "x = info.maxRoot;") < 1
# OLS normal equations: X' resid = 0.
resid = val(src + "x = info.residuals;")
Xd = np.c_[np.ones(T - 1), Y[:-1]]
assert np.max(np.abs(Xd.T @ resid)) < 1e-6
# Sigma is the MLE divisor version.
assert np.allclose(Sigma, resid.T @ resid / (T - 1), atol=1e-10)
# IRF at horizon 0 is chol(Sigma); FEVD rows sum to 100.
irf0 = val(src + "x = info.irf(:, :, 1);")
assert np.allclose(irf0, np.linalg.cholesky(Sigma), atol=1e-10)
for h in (1, 4, 8):
    fevd = val(src + f"x = info.fevd(:, :, {h});")
    assert np.allclose(fevd.sum(axis=1), 100.0, atol=1e-8)
# At h=1 the first variable's FEVD is 100% own shock (Cholesky).
fevd1 = val(src + "x = info.fevd(:, :, 1);")
assert abs(fevd1[0, 0] - 100.0) < 1e-8
# Forecast recursion from estimated parameters.
fc = val(src + "x = info.forecast;")
intercept = val(src + "x = info.intercept;").ravel()
assert np.allclose(fc[0], intercept + A_hat @ Y[-1], atol=1e-10)
assert np.allclose(fc[1], intercept + A_hat @ fc[0], atol=1e-10)
fcse = val(src + "x = info.forecastSE;")
assert np.all(np.diff(fcse, axis=0) >= -1e-12)  # SE grows with h
assert np.allclose(fcse[0], np.sqrt(np.diag(Sigma)), atol=1e-10)
# Long-run forecast approaches the unconditional mean (I-A)^-1 c.
mu = np.linalg.solve(np.eye(2) - A_hat, intercept)
src_long = (f"[coef, Sigma, info] = varmodel({lit(Y)}, 1, "
            "'Horizon', 60); x = info.forecast(60, :);")
assert np.allclose(val(src_long).ravel(), mu, atol=0.02)

# VAR(2) on VAR(1) data: second lag near zero, AIC finite.
src2 = f"[coef, Sigma, info] = varmodel({lit(Y)}, 2); "
A2 = val(src2 + "x = info.A(:, :, 2);")
assert np.max(np.abs(A2)) < 0.12
assert np.isfinite(num(src2 + "x = info.aic;"))

expect_error(f"[c, S] = varmodel({lit(Y[:10])}, 5);")   # too few obs
expect_error(f"[c, S] = varmodel({lit(Y)}, 0);")
expect_error(f"[c, S] = varmodel({lit(Y)}, 1, 'Horizon', 0);")
print("phase 296 varmodel: all tests passed")
