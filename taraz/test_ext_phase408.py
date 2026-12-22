#!/usr/bin/env python3
"""Phase 408 tests: dirichletprocess. Separated-cluster recovery."""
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


# Two tight, well-separated groups around 0 and 10.
src = ("y = [-0.2; 0.1; 0; 0.3; -0.1; 0.2; "
       "9.8; 10.2; 10.1; 9.9; 10.0; 10.3]; "
       "[lab, mu, info] = dirichletprocess(y, 1, 800, 42, 400); ")
lab = val(src + "x = lab;", "x").ravel()
mu = val(src + "x = mu;", "x").ravel()
assert len(lab) == 12
# The partition matches the two groups (label values themselves
# are by first appearance: group one gets label 1).
assert len(set(lab[:6])) == 1 and len(set(lab[6:])) == 1
assert lab[0] != lab[6]
assert float(val(src + "x = info.nClusters;", "x")[0, 0]) == 2
assert abs(float(val(src + "x = info.meanClusters;", "x")[0, 0])
           - 2.0) < 0.5
assert abs(mu[0] - 0.05) < 0.3 and abs(mu[1] - 10.05) < 0.3
sizes = val(src + "x = info.clusterSizes;", "x").ravel()
assert np.allclose(sorted(sizes), [6, 6])
weights = val(src + "x = info.weights;", "x").ravel()
assert abs(weights.sum() - 1.0) < 1e-12
# One tight group with a small concentration: the posterior
# concentrates near a single cluster (the CRP prior mean cluster
# count at alpha=1, n=8 is already about 2.7, so alpha matters).
src1 = ("y = [0.1; -0.1; 0.05; 0; -0.05; 0.08; -0.02; 0.03]; "
        "[lab, mu, info] = dirichletprocess(y, 0.1, 800, 42, 400); ")
assert float(val(src1 + "x = info.meanClusters;", "x")[0, 0]) < 1.8
# Same seed reproduces the labels exactly.
assert np.array_equal(lab, val(src + "x = lab;", "x").ravel())
expect_error("[l, m] = dirichletprocess([1; 2; 3]);")
expect_error("[l, m] = dirichletprocess([1; 2; 3; 4], 0);")
print("phase 408 dirichletprocess: all tests passed")
