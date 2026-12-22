#!/usr/bin/env python3
"""Phase 354 tests: spectralcluster."""
import numpy as np

from mr import run_source, EvalError


def val(src, var):
    return run_source(src).env[var]


def num(src, var="x"):
    return float(val(src, var)[0, 0])


def expect_error(src):
    try:
        run_source(src)
    except EvalError:
        return
    raise AssertionError(f"expected EvalError: {src}")


def src_of(X, args):
    rows = "; ".join(" ".join(f"{v:.4f}" for v in row) for row in X)
    return f"[idx, info] = spectralcluster([{rows}], {args}); "


def purity(idx, truth):
    correct = 0
    for lab in set(idx):
        members = truth[idx == lab]
        correct += max(np.sum(members == 0), np.sum(members == 1))
    return correct / len(truth)


# Concentric rings: k-means on raw data cannot separate these.
rng = np.random.default_rng(3)
t1 = rng.uniform(0, 2 * np.pi, 40)
t2 = rng.uniform(0, 2 * np.pi, 40)
inner = np.column_stack([np.cos(t1), np.sin(t1)]) \
    + rng.normal(0, 0.05, (40, 2))
outer = 3 * np.column_stack([np.cos(t2), np.sin(t2)]) \
    + rng.normal(0, 0.05, (40, 2))
X = np.vstack([inner, outer])
truth = np.array([0] * 40 + [1] * 40)
src = src_of(X, "2, 'NumNeighbors', 5, 'Seed', 0")
idx = val(src + "x = idx;", "x").ravel()
assert purity(idx, truth) > 0.95, purity(idx, truth)
eig = val(src + "x = info.Eigenvalues;", "x").ravel()
assert abs(float(eig[0])) < 1e-8  # normalised Laplacian: lambda1=0
# Two blobs, fully-connected graph.
A = rng.normal(0, 0.3, (15, 2))
B = rng.normal(8, 0.3, (15, 2))
srcb = src_of(np.vstack([A, B]),
              "2, 'SimilarityGraph', 'fully-connected'")
idxb = val(srcb + "x = idx;", "x").ravel()
assert purity(idxb, np.array([0] * 15 + [1] * 15)) == 1.0
# Epsilon graph.
srce = src_of(np.vstack([A, B]),
              "2, 'SimilarityGraph', 'epsilon', 'Epsilon', 1.5")
idxe = val(srce + "x = idx;", "x").ravel()
assert purity(idxe, np.array([0] * 15 + [1] * 15)) == 1.0
expect_error("idx = spectralcluster([0 0;1 1], 3);")
expect_error("idx = spectralcluster([0 0;1 1;2 2], 2, "
             "'SimilarityGraph', 'epsilon');")
expect_error("idx = spectralcluster([0 0;1 1;2 2], 2, "
             "'NumNeighbors', 5);")
expect_error("idx = spectralcluster([0 0;100 100;200 200], 2, "
             "'SimilarityGraph', 'epsilon', 'Epsilon', 1);")
print("phase 354 spectralcluster: all tests passed")
