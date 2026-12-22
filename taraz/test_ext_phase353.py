#!/usr/bin/env python3
"""Phase 353 tests: hdbscan (dbscan taken by phase 287)."""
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
    return f"[idx, info] = hdbscan([{rows}], {args}); "


# Two dense clusters plus two far noise points.
rng = np.random.default_rng(2)
A = rng.normal(0, 0.2, size=(50, 2))
B = rng.normal(8, 0.2, size=(50, 2))
X = np.vstack([A, B, [[4, 4], [-5, 5]]])
src = src_of(X, "5")
idx = val(src + "x = idx;", "x").ravel()
# HDBSCAN legitimately drops some border points as noise; the
# bulk of each cluster must share one label, distinct per cluster.
def majority(v):
    vals, counts = np.unique(v[v > 0], return_counts=True)
    return vals[np.argmax(counts)], counts.max() / len(v)
lab_a, frac_a = majority(idx[:50])
lab_b, frac_b = majority(idx[50:100])
assert frac_a > 0.55 and frac_b > 0.55, (frac_a, frac_b)
assert lab_a != lab_b
assert idx[100] == -1 and idx[101] == -1
assert num(src + "x = info.NumClusters;") == 2
assert num(src + "x = info.NoiseCount;") >= 2
# Different densities: one tight cluster, one broad sparse cluster.
C = rng.normal(0, 0.05, size=(30, 2))
# Sparse ring: far lower density than the tight blob, yet one
# connected structure -- the case a single epsilon cannot serve.
t = np.linspace(0, 2 * np.pi, 40, endpoint=False)
D = np.column_stack([8 + 3 * np.cos(t), 3 * np.sin(t)]) \
    + rng.normal(0, 0.03, (40, 2))
X2 = np.vstack([C, D])
src2 = src_of(X2, "5, 'MinSamples', 3")
idx2 = val(src2 + "x = idx;", "x").ravel()
lab_c, frac_c = majority(idx2[:30])
lab_d, frac_d = majority(idx2[30:])
assert frac_c > 0.55 and frac_d > 0.8, (frac_c, frac_d)
assert lab_c != lab_d
# Leaf selection also finds the two clusters.
src3 = src_of(X, "5, 'ClusterSelectionMethod', 'leaf'")
assert num(src3 + "x = info.NumClusters;") >= 2
# Huge MinClusterSize: no cluster survives.
src4 = src_of(X, "60")
assert num(src4 + "x = info.NumClusters;") == 0
expect_error("idx = hdbscan([0 0;1 1;2 2], 1);")
expect_error("idx = hdbscan([0 0;1 1;2 2], 5);")
expect_error("idx = hdbscan([0 0;1 1;2 2;3 3], 2, 'MinSamples', 9);")
expect_error("idx = hdbscan([0 0;1 1;2 2;3 3], 2, "
             "'ClusterSelectionMethod', 'x');")
print("phase 353 hdbscan: all tests passed")
