#!/usr/bin/env python3
"""Phase 406 tests: bayeslogreg. Independent scipy MAP reference."""
import math

import numpy as np
from scipy.optimize import minimize

from mr import run_source, EvalError


def val(src, var):
    return run_source(src).env[var]


def expect_error(src):
    try:
        run_source(src)
    except EvalError:
        return
    raise AssertionError(f"expected EvalError: {src}")


# Symmetric design: intercept MAP is exactly 0 by symmetry.
src = ("X = [ones(6,1) [-2;-1;0;0;1;2]]; y = [0;0;0;1;1;1]; "
       "[b, C, logEv, info] = bayeslogreg(X, y); ")
b = val(src + "x = b;", "x").ravel()
assert abs(b[0]) < 1e-9
assert b[1] > 0.5  # clear positive slope

# Independent reference: minimise the negative log posterior.
X = np.column_stack([np.ones(6), [-2, -1, 0, 0, 1, 2.0]])
y = np.array([0, 0, 0, 1, 1, 1.0])
tau2 = 10.0


def neg_log_post(beta):
    z = X @ beta
    return float(np.sum(np.logaddexp(0, z) - y * z)
                 + 0.5 * beta @ beta / tau2
                 + 0.5 * len(beta) * math.log(2 * math.pi * tau2))


res = minimize(neg_log_post, np.zeros(2), method="BFGS",
               options={"gtol": 1e-12})
assert np.allclose(b, res.x, atol=1e-6)
prob = 1 / (1 + np.exp(-(X @ res.x)))
w = prob * (1 - prob)
cov_ref = np.linalg.inv((X.T * w) @ X + np.eye(2) / tau2)
C = val(src + "x = C;", "x")
assert np.allclose(C, cov_ref, atol=1e-6)
log_ev_ref = -neg_log_post(res.x) + math.log(2 * math.pi) \
    + 0.5 * np.linalg.slogdet(cov_ref)[1]
assert abs(float(val(src + "x = logEv;", "x")[0, 0])
           - log_ev_ref) < 1e-5
# Fitted probabilities are ordered and bracket 0.5 at x=0 rows.
fit = val(src + "x = info.fittedProb;", "x").ravel()
assert np.all(np.diff(fit) >= 0)
assert abs(fit[2] - 0.5) < 1e-9 and abs(fit[3] - 0.5) < 1e-9
# Predictive probabilities shrink toward 0.5 vs fitted.
pred = val(src + "x = info.predProb;", "x").ravel()
assert np.all(np.abs(pred - 0.5) <= np.abs(fit - 0.5) + 1e-12)
# Complete separation: MAP stays finite thanks to the prior.
srcs = ("X = [ones(4,1) [-2;-1;1;2]]; y = [0;0;1;1]; "
        "[b, C, logEv] = bayeslogreg(X, y); ")
bs = val(srcs + "x = b;", "x").ravel()
assert np.all(np.isfinite(bs)) and bs[1] > 0
expect_error("[b, C] = bayeslogreg([1; 2], [0; 2]);")
expect_error("[b, C] = bayeslogreg([1; 2], [1; 1]);")
expect_error("[b, C] = bayeslogreg([1; 2], [0; 1], 0);")
print("phase 406 bayeslogreg: all tests passed")
