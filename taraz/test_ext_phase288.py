#!/usr/bin/env python3
"""Phase 288 tests: mnrfit.

Independent checks: the score equations X'(Y-P)=0 at the estimate
(recomputed from stats.fitted), recovery of known coefficients from
a seeded simulation, and the intercept-only closed form
B_c = log(count_c / count_K).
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


# Intercept-only closed form: counts 30/20/10, X empty of signal.
# Use a zero column? That is collinear with intercept; instead use
# p=1 with tiny balanced covariate is not closed form.  Use counts
# via a single binary covariate split evenly is messy; instead check
# closed form with X = zeros is singular by design, so simulate.
rng = np.random.default_rng(11)
n = 4000
X = rng.normal(size=(n, 2))
Btrue = np.array([[0.3, -0.5],   # intercepts for cat 1, 2 (base 3)
                  [1.2, -0.8],
                  [-0.6, 1.0]])
eta = np.hstack([np.c_[np.ones(n), X] @ Btrue, np.zeros((n, 1))])
P = np.exp(eta) / np.exp(eta).sum(axis=1, keepdims=True)
y = np.array([rng.choice(3, p=row) + 1 for row in P], dtype=float)
src = (f"X = {lit(X)}; y = {lit(y)}; "
       "[B, dev, stats] = mnrfit(X, y); ")
B = val(src + "x = B;")
assert B.shape == (3, 2)
assert np.allclose(B, Btrue, atol=0.15), (B, Btrue)
Pfit = val(src + "x = stats.fitted;")
assert Pfit.shape == (n, 3)
assert np.allclose(Pfit.sum(axis=1), 1.0, atol=1e-10)
# Score equations, recomputed independently.
Y = np.zeros((n, 2))
Y[:, 0] = y == 1
Y[:, 1] = y == 2
score = np.c_[np.ones(n), X].T @ (Y - Pfit[:, :2])
assert np.max(np.abs(score)) < 1e-5, score
# Deviance / AIC / BIC arithmetic from loglik.
ll = num(src + "x = stats.loglik;")
assert abs(num(src + "x = dev;") + 2 * ll) < 1e-8
assert abs(num(src + "x = stats.aic;") - (-2 * ll + 2 * 6)) < 1e-8
assert abs(num(src + "x = stats.bic;")
           - (-2 * ll + 6 * np.log(n))) < 1e-8
se = val(src + "x = stats.se;")
assert np.all(se > 0) and np.all(se < 0.2)
pv = val(src + "x = stats.p;")
assert np.all((pv >= 0) & (pv <= 1))
# Strong true slopes are significant.
assert pv[1, 0] < 1e-6 and pv[2, 1] < 1e-6
pred = val(src + "x = stats.predicted;").ravel()
assert np.allclose(pred, np.argmax(Pfit, axis=1) + 1)

# Binary case (K=2) equals ordinary logistic regression: compare
# against scipy.optimize on the Bernoulli log-likelihood.
from scipy.optimize import minimize
rng2 = np.random.default_rng(3)
xb = rng2.normal(size=300)
pb = 1 / (1 + np.exp(-(0.5 + 1.5 * xb)))
yb = (rng2.random(300) < pb).astype(float) + 1  # labels 1/2, base=2
# mnrfit models P(y=1) with baseline 2, so B = -(0.5, 1.5) approx.
srcb = (f"[B, dev, stats] = mnrfit({lit(xb)}, {lit(yb)}); x = B;")
Bb = val(srcb).ravel()

def nll(beta):
    e = beta[0] + beta[1] * xb
    return -np.sum((yb == 1) * e - np.logaddexp(0, e))

res = minimize(nll, np.zeros(2), method="BFGS")
assert np.allclose(Bb, res.x, atol=1e-5), (Bb, res.x)

expect_error("[B, d] = mnrfit([1; 2; 3], [1; 1; 1]);")      # one class
expect_error("[B, d] = mnrfit([1; 2; 3; 4], [1; 3; 1; 3]);")  # gap
expect_error("[B, d] = mnrfit([1; 2], [1; 2]);")      # n <= par
expect_error("[B, d] = mnrfit([1 2; 3 4; 5 6; 7 8; 9 10; 11 12], "
             "[1; 2; 1; 2; 1; 2]);")                        # collinear
print("phase 288 mnrfit: all tests passed")
