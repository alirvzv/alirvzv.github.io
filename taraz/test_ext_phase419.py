#!/usr/bin/env python3
"""Phase 419 tests: vecm.

Seeded VECM with known alpha/beta: recovery, Pi = alpha*beta',
log-likelihood recomputed from the returned residuals, forecast
shape and widening standard errors, rank 0 and rank k edge cases,
error paths.
"""
import numpy as np

from mr import run_source, EvalError


def env(src):
    return run_source(src).env


def lit(Y):
    Y = np.atleast_2d(np.asarray(Y, dtype=float))
    return "[" + "; ".join(" ".join(repr(float(v)) for v in row)
                           for row in Y) + "]"


def expect_error(src):
    try:
        run_source(src)
    except EvalError:
        return
    raise AssertionError(f"expected EvalError: {src}")


rng = np.random.default_rng(13)
n = 800
alpha_true = np.array([-0.05, 0.35])  # beta'alpha = -0.4 < 0
beta_true = np.array([1.0, -1.0])
Y = np.zeros((n, 2))
for t in range(1, n):
    ect = beta_true @ Y[t - 1]
    Y[t] = Y[t - 1] + alpha_true * ect + rng.normal(size=2) * 0.7
r = env(f"model = vecm({lit(Y)}, 1, 'Lags', 2, 'Horizon', 12);")
m = r["model"].data[0][0]
beta = m["Beta"].ravel()
alpha_m = m["Alpha"].ravel()
assert abs(beta[0] - 1.0) < 1e-12
assert abs(beta[1] + 1.0) < 0.1, beta
assert alpha_m[1] > 0.15, alpha_m            # strong correction
assert abs(alpha_m[0]) < 0.2, alpha_m
assert np.allclose(m["Pi"], np.outer(alpha_m, beta), atol=1e-10)
assert m["Gamma"].shape == (2, 2, 1)
# Log-likelihood recomputed from residuals.
resid = m["Residuals"]
nobs = len(resid)
sigma = resid.T @ resid / nobs
assert np.allclose(m["Sigma"], sigma, atol=1e-10)
ll = -0.5 * nobs * (2 * np.log(2 * np.pi)
                    + np.log(np.linalg.det(sigma)) + 2)
assert abs(float(m["LogLikelihood"][0, 0]) - ll) < 1e-8
fc, se = m["Forecast"], m["ForecastSE"]
assert fc.shape == (12, 2) and se.shape == (12, 2)
assert np.all(np.diff(se, axis=0) > -1e-12)  # SE never shrinks
assert se[-1, 0] > se[0, 0]
# One-step forecast error is of innovation size on held-out data.
r2 = env(f"model = vecm({lit(Y[:-1])}, 1, 'Lags', 2, 'Horizon', 1);")
fc1 = r2["model"].data[0][0]["Forecast"].ravel()
assert np.all(np.abs(fc1 - Y[-1]) < 3.0)
# Rank 0: Pi is zero; rank k: beta is the identity.
r0 = env(f"model = vecm({lit(Y)}, 0);")
m0 = r0["model"].data[0][0]
assert np.allclose(m0["Pi"], 0) and m0["Alpha"].shape[1] == 0
rk = env(f"model = vecm({lit(Y)}, 2);")
assert np.allclose(rk["model"].data[0][0]["Beta"], np.eye(2))
expect_error(f"vecm({lit(Y)}, 3);")
expect_error(f"vecm({lit(Y)}, -1);")
expect_error(f"vecm({lit(Y[:20])}, 1);")
expect_error(f"vecm({lit(Y)}, 1, 'Lags', 0);")
print("phase 419 vecm: all tests passed")
