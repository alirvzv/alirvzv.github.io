#!/usr/bin/env python3
"""Phase 409 tests: vb. ELBO monotonicity + OLS/true-value checks."""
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


src = ("X = [ones(5,1) (1:5)']; y = [1.1; 2.9; 5.2; 6.8; 9.1]; "
       "[b, C, elbo, info] = vb(X, y); ")
elbo = val(src + "x = elbo;", "x").ravel()
# CAVI coordinate ascent: ELBO never decreases (tiny fp slack).
assert np.all(np.diff(elbo) >= -1e-9)
assert len(elbo) >= 2
b = val(src + "x = b;", "x").ravel()
X = np.column_stack([np.ones(5), np.arange(1.0, 6.0)])
y = np.array([1.1, 2.9, 5.2, 6.8, 9.1])
ols = np.linalg.lstsq(X, y, rcond=None)[0]
# Weak prior: variational mean close to OLS, slope near 2.
assert np.allclose(b, ols, atol=0.05)
assert abs(b[1] - 2.0) < 0.05
C = val(src + "x = C;", "x")
assert np.all(np.linalg.eigvalsh(C) > 0)
# Residual sd about 0.28 by hand (residuals of the 2x-0.9 line).
sigma = float(val(src + "x = info.sigmaMean;", "x")[0, 0])
assert 0.1 < sigma < 0.6
assert bool(val(src + "x = info.converged;", "x")[0, 0]) is True
# ELBO is a lower bound on log evidence: compare with the exact
# evidence of the corresponding model family is not identical
# (different prior coupling), so instead check the bound improves
# over the first sweep and is finite.
assert np.isfinite(elbo[-1]) and elbo[-1] > elbo[0]
# Strong prior shrinks the mean toward zero.
src2 = src.replace("vb(X, y)", "vb(X, y, 0.001)")
b2 = val(src2 + "x = b;", "x").ravel()
assert np.all(np.abs(b2) < np.abs(b))
expect_error("[b, C] = vb([1 2; 3 4], [1; 2]);")
expect_error("[b, C] = vb([1; 2; 3], [1; 2; 3], -1);")
print("phase 409 vb: all tests passed")
