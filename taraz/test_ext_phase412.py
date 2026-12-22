#!/usr/bin/env python3
"""Phase 412 tests: particlefilter2 vs exact Kalman filter."""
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


# Exact Kalman filter for the local-level model, x0=0 with the
# first state drawn N(0, sigmaState^2) as in the particle filter.
y = np.array([1.0, 1.2, 0.9, 1.1, 1.3, 1.6, 1.5, 1.9])
ss, so = 0.3, 0.5
x_pred, P_pred = 0.0, ss ** 2
xf_ref, ll_ref = [], 0.0
for t in range(len(y)):
    S = P_pred + so ** 2
    innov = y[t] - x_pred
    ll_ref += -0.5 * (math.log(2 * math.pi * S) + innov ** 2 / S)
    K = P_pred / S
    xf_ref.append(x_pred + K * innov)
    Pf = P_pred * (1 - K)
    x_pred, P_pred = xf_ref[-1], Pf + ss ** 2

for method in ("bootstrap", "auxiliary"):
    src = (f"[xh, ess, ll, info] = particlefilter2("
           f"[1 1.2 0.9 1.1 1.3 1.6 1.5 1.9], 8000, 42, 0.3, 0.5, "
           f"'{method}'); ")
    xh = val(src + "x = xh;", "x").ravel()
    ess = val(src + "x = ess;", "x").ravel()
    ll = float(val(src + "x = ll;", "x")[0, 0])
    assert np.allclose(xh, xf_ref, atol=0.08), method
    # Log-likelihood estimate within Monte Carlo error of exact.
    assert abs(ll - ll_ref) < 0.35, (method, ll, ll_ref)
    assert np.all(ess >= 1) and np.all(ess <= 8000)
    assert val(src + "x = info.method;", "x") == method
# Same seed reproduces exactly.
src_b = ("[xh, ess, ll] = particlefilter2([1 1.2 0.9 1.1], "
         "2000, 42, 0.3, 0.5, 'auxiliary'); ")
assert float(val(src_b + "x = ll;", "x")[0, 0]) == \
    float(val(src_b + "x = ll;", "x")[0, 0])
expect_error("[x, e] = particlefilter2([1 2], 5);")
expect_error("[x, e] = particlefilter2([1 2], 100, 1, 0.3, 0.5, "
             "'banana');")
expect_error("[x, e] = particlefilter2([1 2], 100, 1, -0.3);")
print("phase 412 particlefilter2: all tests passed")
