#!/usr/bin/env python3
"""Phase 215 tests: glmfit2 (logistic regression)."""
import numpy as np

from mr import run_source, EvalError


def expect_error(src):
    try:
        run_source(src)
    except EvalError:
        return
    raise AssertionError(f"expected EvalError: {src}")


# Two groups: success 1/4 at x=0, 3/4 at x=1.
# b0 = log(1/3), b1 = log(9); fitted 0.25 / 0.75;
# se from inverse Fisher information [[4/3,-4/3],[-4/3,8/3]].
it = run_source("[b, dev, stats] = glmfit2([0;0;0;0;1;1;1;1], "
                "[0;0;0;1;1;1;1;0], 'binomial'); "
                "se = stats.se; fit = stats.fitted; "
                "conv = stats.converged; p = stats.p;")
assert np.allclose(it.env["b"].ravel(),
                   [np.log(1 / 3), np.log(9)], atol=1e-8)
assert np.allclose(it.env["fit"].ravel(),
                   [0.25] * 4 + [0.75] * 4, atol=1e-8)
assert np.allclose(it.env["se"].ravel(),
                   [np.sqrt(4 / 3), np.sqrt(8 / 3)], atol=1e-8)
ll = 2 * np.log(0.25) + 6 * np.log(0.75)
assert abs(it.env["dev"][0, 0] - (-2 * ll)) < 1e-8
assert bool(it.env["conv"][0, 0]) is True
assert np.all((it.env["p"] > 0) & (it.env["p"] < 1))

# Grouped [successes trials] form gives the same fit.
it = run_source("b = glmfit2([0; 1], [1 4; 3 4]);")
assert np.allclose(it.env["b"].ravel(),
                   [np.log(1 / 3), np.log(9)], atol=1e-8)

# Proportion + Weights form too.
it = run_source("b = glmfit2([0; 1], [0.25; 0.75], "
                "'Weights', [4; 4]);")
assert np.allclose(it.env["b"].ravel(),
                   [np.log(1 / 3), np.log(9)], atol=1e-8)

# Probit link: b0 = Phi^-1(0.25), b1 = Phi^-1(0.75)-Phi^-1(0.25).
from scipy.special import ndtri
it = run_source("b = glmfit2([0;0;0;0;1;1;1;1], "
                "[0;0;0;1;1;1;1;0], 'Link', 'probit');")
assert np.allclose(it.env["b"].ravel(),
                   [ndtri(0.25), ndtri(0.75) - ndtri(0.25)],
                   atol=1e-8)

# No constant: eta = b*x with eta(1) = log 3 (p = 3/4) and
# eta(2) = log 9 (p = 9/10), so b = log 3 exactly.
it = run_source("b = glmfit2([1; 2], [3 4; 9 10], "
                "'Constant', 'off');")
assert np.allclose(it.env["b"].ravel(), [np.log(3)], atol=1e-8)

# Complete separation is reported, not hidden: converged = false.
it = run_source("[b, dev, stats] = glmfit2([0;0;1;1], [0;0;1;1]); "
                "conv = stats.converged;")
assert bool(it.env["conv"][0, 0]) is False

expect_error("b = glmfit2([0; 1], [0; 2]);")          # y not 0/1
expect_error("b = glmfit2([0; 1], [5 4; 1 4]);")      # succ > trials
expect_error("b = glmfit2([1 1; 1 1; 1 1], [0; 1; 0]);")  # collinear
expect_error("b = glmfit2([0; 1], [0; 1], 'Link', 'identity');")

print("phase 215: all tests passed")
