#!/usr/bin/env python3
"""Phase 213 tests: pca2 (principal component analysis)."""
import numpy as np

from mr import run_source, EvalError


def expect_error(src):
    try:
        run_source(src)
    except EvalError:
        return
    raise AssertionError(f"expected EvalError: {src}")


# Perfectly collinear data: one component carries all variance.
# Direction (1,2)/sqrt(5); latent1 = 25/3 (hand-computed).
it = run_source("[coeff, score, latent, tsq, explained, mu, cum] = "
                "pca2([1 2; 2 4; 3 6; 4 8]);")
r5 = np.sqrt(5)
assert np.allclose(it.env["coeff"],
                   [[1 / r5, 2 / r5], [2 / r5, -1 / r5]])
assert np.allclose(it.env["latent"], [[25 / 3], [0]], atol=1e-12)
assert np.allclose(it.env["explained"], [[100], [0]], atol=1e-10)
assert np.allclose(it.env["cum"], [[100], [100]], atol=1e-10)
assert np.allclose(it.env["mu"], [[2.5, 5]])
assert np.allclose(it.env["score"][:, 0],
                   r5 * np.array([-1.5, -0.5, 0.5, 1.5]))
assert np.allclose(it.env["score"][:, 1], 0, atol=1e-12)
# Hotelling T2 = score1^2 / latent1
assert np.allclose(it.env["tsq"].ravel(),
                   [1.35, 0.15, 0.15, 1.35])

# Diagonal covariance diag(8/3, 2/3): latent and explained by hand.
it = run_source("[coeff, score, latent, tsq, explained, mu, cum] = "
                "pca2([2 0; -2 0; 0 1; 0 -1]);")
assert np.allclose(it.env["coeff"], np.eye(2))
assert np.allclose(it.env["latent"], [[8 / 3], [2 / 3]])
assert np.allclose(it.env["explained"], [[80], [20]])
assert np.allclose(it.env["cum"], [[80], [100]])

# Standardized (correlation) PCA of collinear data: latent = [2; 0],
# scale = column std = [sqrt(5/3), 2*sqrt(5/3)].
it = run_source("[coeff, score, latent, tsq, explained, mu, cum, "
                "scale] = pca2([1 2; 2 4; 3 6; 4 8], "
                "'Standardize', true);")
assert np.allclose(it.env["latent"], [[2], [0]], atol=1e-12)
assert np.allclose(it.env["scale"],
                   [[np.sqrt(5 / 3), 2 * np.sqrt(5 / 3)]])
assert np.allclose(it.env["coeff"][:, 0],
                   [1 / np.sqrt(2), 1 / np.sqrt(2)])

# NumComponents truncates; reconstruction with all components is exact.
it = run_source("X = [1 3; 2 1; 4 5; 3 2; 5 4]; "
                "[coeff, score, latent] = pca2(X, "
                "'NumComponents', 1); "
                "[c2, s2, l2, t2, e2, mu2] = pca2(X); "
                "rec = s2 * c2' + mu2;")
assert it.env["coeff"].shape == (2, 1)
assert it.env["score"].shape == (5, 1)
assert np.allclose(it.env["rec"], [[1, 3], [2, 1], [4, 5],
                                   [3, 2], [5, 4]], atol=1e-10)
# coeff orthonormal, latent descending and summing to total variance
c2 = it.env["c2"]
assert np.allclose(c2.T @ c2, np.eye(2), atol=1e-12)
lat = it.env["l2"].ravel()
assert lat[0] >= lat[1] >= 0

# 'eig' algorithm agrees with 'svd' on latent.
it = run_source("[c1, s1, l1] = pca2([1 3; 2 1; 4 5; 3 2], "
                "'Algorithm', 'eig'); "
                "[c2, s2, l2] = pca2([1 3; 2 1; 4 5; 3 2]);")
assert np.allclose(it.env["l1"], it.env["l2"], atol=1e-10)
assert np.allclose(np.abs(it.env["c1"]), np.abs(it.env["c2"]),
                   atol=1e-10)

expect_error("c = pca2([1 2]);")                      # one observation
expect_error("c = pca2([1 2; 3 4], 'NumComponents', 3);")
expect_error("c = pca2([1 5; 2 5; 3 5], 'Standardize', true);")
expect_error("c = pca2([1 2; 3 4], 'Algorithm', 'qr');")

print("phase 213: all tests passed")
