#!/usr/bin/env python3
"""Phase 293 tests: gmmfit.

Seeded two-component mixture with known parameters; recovery of
weights/means, posterior rows summing to 1, log-likelihood at least
the value at the true parameters (recomputed here), BIC preferring
K=2 over K=1 and K=3 on this data, and seed reproducibility.
"""
import numpy as np

from mr import run_source, EvalError


def val(src, var="x"):
    return np.asarray(run_source(src).env[var], dtype=float)


def num(src, var="x"):
    return float(val(src, var)[0, 0])


def lit(X):
    X = np.atleast_2d(np.asarray(X, dtype=float))
    return "[" + "; ".join(" ".join(repr(float(v)) for v in row)
                            for row in X) + "]"


def expect_error(src):
    try:
        run_source(src)
    except EvalError:
        return
    raise AssertionError(f"expected EvalError: {src}")


rng = np.random.default_rng(13)
n1, n2 = 300, 200
X = np.vstack([rng.normal([0, 0], [1, 0.5], size=(n1, 2)),
               rng.normal([4, 3], [0.7, 1.2], size=(n2, 2))])
src = f"[w, mu, Sigma, info] = gmmfit({lit(X)}, 2, 'Seed', 1); "
w = val(src + "x = w;").ravel()
mu = val(src + "x = mu;")
assert abs(w.sum() - 1) < 1e-10
assert abs(w[0] - 0.6) < 0.06, w          # sorted descending
assert np.allclose(mu[0], [0, 0], atol=0.25), mu
assert np.allclose(mu[1], [4, 3], atol=0.25), mu
post = val(src + "x = info.posterior;")
assert np.allclose(post.sum(axis=1), 1.0, atol=1e-9)
cluster = val(src + "x = info.cluster;").ravel()
truth = np.r_[np.ones(n1), 2 * np.ones(n2)]
assert np.mean(cluster == truth) > 0.95
# Sigma slices are symmetric PSD.
for c in (1, 2):
    S = val(src + f"x = Sigma(:, :, {c});")
    assert np.allclose(S, S.T, atol=1e-10)
    assert np.all(np.linalg.eigvalsh(S) > 0)
# Log-likelihood at the fit >= at the true parameters.
def mix_ll(weights, mus, covs):
    dens = np.zeros(len(X))
    for wc, muc, cov in zip(weights, mus, covs):
        d = X - muc
        dens += wc * np.exp(-0.5 * np.sum(
            d @ np.linalg.inv(cov) * d, axis=1)) / np.sqrt(
            (2 * np.pi) ** 2 * np.linalg.det(cov))
    return np.sum(np.log(dens))

ll_true = mix_ll([0.6, 0.4], [[0, 0], [4, 3]],
                 [np.diag([1, 0.25]), np.diag([0.49, 1.44])])
assert num(src + "x = info.loglik;") >= ll_true - 1.0
# BIC model choice.
bic = {}
for K in (1, 2, 3):
    bic[K] = num(f"[w, mu, S, info] = gmmfit({lit(X)}, {K}, "
                 "'Seed', 1); x = info.bic;")
assert bic[2] < bic[1] and bic[2] < bic[3], bic
# Seed reproducibility, exact.
ll_a = num(src + "x = info.loglik;")
ll_b = num(f"[w, mu, S, info] = gmmfit({lit(X)}, 2, 'Seed', 1); "
           "x = info.loglik;")
assert ll_a == ll_b
# Diagonal and spherical types run and respect the structure.
srcd = (f"[w, mu, Sigma, info] = gmmfit({lit(X)}, 2, "
        "'CovarianceType', 'diagonal', 'Seed', 1); "
        "x = Sigma(:, :, 1);")
Sd = val(srcd)
assert Sd[0, 1] == 0 and Sd[1, 0] == 0
srcs = (f"[w, mu, Sigma, info] = gmmfit({lit(X)}, 2, "
        "'CovarianceType', 'spherical', 'Seed', 1); "
        "x = Sigma(:, :, 1);")
Ss = val(srcs)
assert abs(Ss[0, 0] - Ss[1, 1]) < 1e-12 and Ss[0, 1] == 0

expect_error(f"[w, mu] = gmmfit({lit(X)}, 0);")
expect_error("[w, mu] = gmmfit([0 0; 1 1], 5);")     # K > n
expect_error(f"[w, mu] = gmmfit({lit(X)}, 2, "
             "'CovarianceType', 'x');")
print("phase 293 gmmfit: all tests passed")
