#!/usr/bin/env python3
"""Phase 405 tests: bayeslinreg. Independent closed-form reference."""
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


# Reference computed from the NIG conjugacy formulas directly.
X = np.column_stack([np.ones(5), np.arange(1.0, 6.0)])
y = np.array([1.1, 2.9, 5.2, 6.8, 9.1])
tau2, a0, b0 = 100.0, 0.01, 0.01
n, p = X.shape
Vn = np.linalg.inv(X.T @ X + np.eye(p) / tau2)
mn = Vn @ X.T @ y
an = a0 + n / 2
bn = b0 + 0.5 * (y @ y - mn @ np.linalg.inv(Vn) @ mn)
log_ev = (-0.5 * n * math.log(2 * math.pi) - 0.5 * p * math.log(tau2)
          + 0.5 * np.linalg.slogdet(Vn)[1] + a0 * math.log(b0)
          - an * math.log(bn) + math.lgamma(an) - math.lgamma(a0))
beta_cov = bn / (an - 1) * Vn

src = ("X = [ones(5,1) (1:5)']; y = [1.1; 2.9; 5.2; 6.8; 9.1]; "
       "[b, C, logEv, info] = bayeslinreg(X, y); ")
b = val(src + "x = b;", "x").ravel()
assert np.allclose(b, mn, atol=1e-10)
C = val(src + "x = C;", "x")
assert np.allclose(C, beta_cov, atol=1e-10)
assert abs(float(val(src + "x = logEv;", "x")[0, 0]) - log_ev) < 1e-9
# Posterior mean is shrunk slightly toward zero vs OLS (tau2 finite).
ols = np.linalg.lstsq(X, y, rcond=None)[0]
assert np.all(np.abs(b) < np.abs(ols))
# Slope near the hand value 2, intercept near -0.9.
assert abs(b[1] - 2.0) < 0.05 and abs(b[0] + 0.9) < 0.1
# df = 2*an = 10.02, sigma2 mean = bn/(an-1).
assert abs(float(val(src + "x = info.df;", "x")[0, 0]) - 2 * an) < 1e-12
assert abs(float(val(src + "x = info.sigma2Mean;", "x")[0, 0])
           - bn / (an - 1)) < 1e-12
# Predictive mean at training points equals X*mn; predictive sd
# exceeds the noise sd (parameter uncertainty adds).
pred = val(src + "x = info.predMean;", "x").ravel()
assert np.allclose(pred, X @ mn, atol=1e-10)
pred_sd = val(src + "x = info.predSd;", "x").ravel()
assert np.all(pred_sd > math.sqrt(bn / an))
# Stronger prior (small tau2) shrinks more and changes evidence.
src2 = src.replace("bayeslinreg(X, y)", "bayeslinreg(X, y, 0.01)")
b2 = val(src2 + "x = b;", "x").ravel()
assert np.all(np.abs(b2) < np.abs(b))
expect_error("[b, C] = bayeslinreg([1 2; 3 4], [1; 2; 3]);")
expect_error("[b, C] = bayeslinreg([1; 2], [1; 2], -1);")
print("phase 405 bayeslinreg: all tests passed")
