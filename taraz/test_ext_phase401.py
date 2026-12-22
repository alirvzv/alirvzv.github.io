#!/usr/bin/env python3
"""Phase 401 tests: gibbs. Known-truth regression recovery."""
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


# y = 1 + 2x + 0.3 sin(7x): deterministic pseudo-noise, sd ~0.21.
base = ("x = linspace(0, 4, 40)'; X = [ones(40,1) x]; "
        "y = 1 + 2*x + 0.3*sin(7*x); ")
src = base + "[beta, sigma, info] = gibbs(X, y, 4000, 42, 1000); "
beta = val(src + "x = beta;", "x")
sigma = val(src + "x = sigma;", "x").ravel()
assert beta.shape == (4000, 2) and sigma.shape == (4000,)
mean = beta.mean(axis=0)
# Posterior mean within a few posterior sds of the truth [1, 2];
# posterior sd of slope is about 0.21/sqrt(sum((x-xbar)^2)) ~ 0.03.
assert abs(mean[0] - 1.0) < 0.15
assert abs(mean[1] - 2.0) < 0.1
assert 0.12 < sigma.mean() < 0.35
# info summaries match the samples; ESS is a healthy fraction.
info_mean = val(src + "x = info.betaMean;", "x").ravel()
assert np.allclose(info_mean, mean, atol=1e-12)
ess = val(src + "x = info.ess;", "x").ravel()
assert np.all(ess > 400) and np.all(ess <= 4000)
# Same seed reproduces exactly; a different seed does not.
beta_again = val(src + "x = beta;", "x")
assert np.array_equal(beta, beta_again)
src_b = base + "[beta, sigma] = gibbs(X, y, 4000, 43, 1000); "
assert not np.array_equal(beta, val(src_b + "x = beta;", "x"))
expect_error("[b, s] = gibbs([1 2; 3 4], [1; 2], 100);")
expect_error("[b, s] = gibbs([1; 2; 3], [1; 2], 100);")
expect_error("[b, s] = gibbs([1; 2; 3], [1; 2; 3], 5);")
print("phase 401 gibbs: all tests passed")
