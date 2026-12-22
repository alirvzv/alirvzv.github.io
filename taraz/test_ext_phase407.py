#!/usr/bin/env python3
"""Phase 407 tests: gpReg. Exact GP formulas as reference."""
import math

import numpy as np

from mr import run_source, EvalError


def val(src, var):
    return run_source(src).env[var]


def expect_error(src):
    try:
        run_source(src)
    except EvalError:
        return
    raise AssertionError(f"expected EvalError: {src}")


# Fixed hyperparameters: compare against the textbook GP posterior
# computed independently here.
X = np.arange(0.0, 3.01, 0.5).reshape(-1, 1)
y = np.sin(X.ravel())
Xt = np.array([[0.25], [1.25], [2.75]])
ls, sf2, sn2 = 1.0, 1.0, 1e-6


def kern(A, B):
    d2 = (A - B.T) ** 2 if A.shape[1] == 1 else None
    return sf2 * np.exp(-0.5 * d2 / ls ** 2)


K = kern(X, X) + sn2 * np.eye(len(X))
Ks = kern(X, Xt)
mu_ref = y.mean() + Ks.T @ np.linalg.solve(K, y - y.mean())
var_ref = sf2 - np.sum(Ks * np.linalg.solve(K, Ks), axis=0)

src = ("X = (0:0.5:3)'; y = sin(X); "
       "[mu, sd, info] = gpReg(X, y, [0.25; 1.25; 2.75], "
       "[1 1 1e-6]); ")
mu = val(src + "x = mu;", "x").ravel()
sd = val(src + "x = sd;", "x").ravel()
assert np.allclose(mu, mu_ref, atol=1e-8)
assert np.allclose(sd, np.sqrt(np.maximum(var_ref, 0)), atol=1e-6)
# Near-noiseless interpolation of sin at midpoints.
assert np.allclose(mu, np.sin(Xt.ravel()), atol=0.02)
assert np.all(sd < 0.1)

# Optimised hyperparameters: log marginal likelihood at the
# optimum must beat the fixed-hyperparameter value, and the
# fitted noise must be small for noiseless data.
src2 = ("X = (0:0.5:3)'; y = sin(X); "
        "[mu, sd, info] = gpReg(X, y, [0.25; 1.25; 2.75]); ")
mu2 = val(src2 + "x = mu;", "x").ravel()
assert np.allclose(mu2, np.sin(Xt.ravel()), atol=0.05)
ll_opt = float(val(src2 + "x = info.logMargLik;", "x")[0, 0])
ll_fixed = float(val(src + "x = info.logMargLik;", "x")[0, 0])
assert ll_opt >= ll_fixed - 1e-6
assert float(val(src2 + "x = info.noiseVar;", "x")[0, 0]) < 0.01
assert float(val(src2 + "x = info.lengthScale;", "x")[0, 0]) > 0
# Far extrapolation reverts to the mean with sd near signal sd.
src3 = ("X = (0:0.5:3)'; y = sin(X); "
        "[mu, sd, info] = gpReg(X, y, 100, [1 1 1e-6]); ")
assert abs(float(val(src3 + "x = mu;", "x")[0, 0])
           - float(y.mean())) < 1e-6
assert abs(float(val(src3 + "x = sd;", "x")[0, 0]) - 1.0) < 1e-6
expect_error("[mu, sd] = gpReg([1;2], [1;2], 1.5);")
expect_error("[mu, sd] = gpReg([1;2;3], [1;2;3], [1 2]);")
expect_error("[mu, sd] = gpReg([1;2;3], [1;2;3], 1.5, [1 -1 1]);")
print("phase 407 gpReg: all tests passed")
