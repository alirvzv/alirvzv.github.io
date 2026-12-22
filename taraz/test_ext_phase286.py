#!/usr/bin/env python3
"""Phase 286 tests: kernelpca.

Independent references: with a linear kernel the latent values must
equal the eigenvalues of the sample covariance (numpy eigvalsh), the
score variance must equal latent, and explained must sum to 100.
RBF kernel PCA must separate two concentric rings on component 1,
which no linear projection can do.
"""
import numpy as np

from mr import run_source, EvalError


def val(src, var):
    return np.asarray(run_source(src).env[var], dtype=float)


def num(src, var="x"):
    return float(val(src, var)[0, 0])


def expect_error(src):
    try:
        run_source(src)
    except EvalError:
        return
    raise AssertionError(f"expected EvalError: {src}")


def lit(X):
    X = np.atleast_2d(np.asarray(X, dtype=float))
    return "[" + "; ".join(" ".join(repr(float(v)) for v in row)
                            for row in X) + "]"


rng = np.random.default_rng(7)
X = rng.normal(size=(60, 3)) @ np.array(
    [[2.0, 0.5, 0.0], [0.0, 1.0, 0.3], [0.0, 0.0, 0.4]]) + [5, -2, 1]
src = (f"X = {lit(X)}; "
       "[score, latent, explained, info] = kernelpca(X, 'Kernel', "
       "'linear'); ")
lat = val(src + "x = latent;", "x").ravel()
cov_eig = np.linalg.eigvalsh(np.cov(X.T))[::-1]
assert np.allclose(lat, cov_eig, rtol=1e-8, atol=1e-10), (lat, cov_eig)
score = val(src + "x = score;", "x")
assert np.allclose(score.var(axis=0, ddof=1), lat, rtol=1e-8)
assert np.allclose(score.mean(axis=0), 0, atol=1e-10)
# Scores are mutually uncorrelated (diagonal covariance).
C = np.cov(score.T)
assert np.allclose(C - np.diag(np.diag(C)), 0, atol=1e-8)
expl = val(src + "x = explained;", "x").ravel()
assert abs(expl.sum() - 100.0) < 1e-8
assert abs(num(src + "x = info.cumExplained(end);") - 100.0) < 1e-8
assert num(src + "x = info.rank;") == 3

# NumComponents truncates.
s2 = (f"X = {lit(X)}; "
      "[score, latent] = kernelpca(X, 'Kernel', 'linear', "
      "'NumComponents', 2); ")
assert val(s2 + "x = size(score);", "x").ravel().tolist() == [60, 2]

# RBF: concentric rings, inner radius 1, outer radius 3.
th = np.linspace(0, 2 * np.pi, 40, endpoint=False)
ring = np.vstack([np.c_[np.cos(th), np.sin(th)],
                  3 * np.c_[np.cos(th), np.sin(th)]])
s3 = (f"X = {lit(ring)}; "
       "[score, latent, explained] = kernelpca(X, 'Kernel', 'rbf', "
       "'Gamma', 0.5, 'NumComponents', 1); x = score;")
sc = val(s3, "x").ravel()
inner, outer = sc[:40], sc[40:]
# First component separates the rings: ranges do not overlap.
assert inner.max() < outer.min() or outer.max() < inner.min(), \
    (inner.min(), inner.max(), outer.min(), outer.max())

# Polynomial kernel runs and explained sums to 100 over full rank.
s4 = (f"X = {lit(X)}; "
       "[score, latent, explained] = kernelpca(X, 'Kernel', 'poly', "
       "'Degree', 2); x = sum(explained);")
assert abs(num(s4) - 100.0) < 1e-6

expect_error("[s, l] = kernelpca([1 2; 3 4]);")            # n < 3
expect_error("[s, l] = kernelpca([1 1; 1 1; 1 1]);")       # identical
expect_error("[s, l] = kernelpca([0 0; 1 0; 0 1], 'Kernel', 'x');")
expect_error("[s, l] = kernelpca([0 0; 1 0; 0 1], 'Gamma', -1);")
expect_error("[s, l] = kernelpca([0 0; 1 0; 0 1], "
             "'NumComponents', 9);")
print("phase 286 kernelpca: all tests passed")
