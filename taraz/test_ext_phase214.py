#!/usr/bin/env python3
"""Phase 214 tests: kmeans2 and silhouette."""
import numpy as np

from mr import run_source, EvalError


def expect_error(src):
    try:
        run_source(src)
    except EvalError:
        return
    raise AssertionError(f"expected EvalError: {src}")


# Two obvious clusters; centres (0.05,0) and (5.05,5) by hand,
# sumd = 2*(0.05^2) = 0.005 per cluster.
it = run_source("[idx, C, sumd, D, sil] = kmeans2("
                "[0 0; 0.1 0; 5 5; 5.1 5], 2);")
idx = it.env["idx"].ravel()
assert idx[0] == idx[1] and idx[2] == idx[3] and idx[0] != idx[2]
centres = sorted(map(tuple, it.env["C"]))
assert np.allclose(centres, [(0.05, 0.0), (5.05, 5.0)])
assert np.allclose(sorted(it.env["sumd"].ravel()), [0.005, 0.005])
assert it.env["D"].shape == (4, 2)
assert it.env["sil"][0, 0] > 0.95

# Deterministic: same Seed, same answer, byte for byte.
src = ("X = [0 0; 1 0; 0 1; 10 10; 11 10; 10 11; 5 0; 5 1]; "
       "[idx, C] = kmeans2(X, 3, 'Seed', 7, 'Replicates', 10);")
a, b = run_source(src), run_source(src)
assert np.array_equal(a.env["idx"], b.env["idx"])
assert np.array_equal(a.env["C"], b.env["C"])

# k = 1: centre is the mean, silhouette undefined (NaN).
it = run_source("[idx, C, sumd, D, sil] = kmeans2([0; 2; 4], 1);")
assert np.allclose(it.env["C"], [[2]])
assert np.allclose(it.env["sumd"], [[8]])  # 4+0+4
assert np.isnan(it.env["sil"][0, 0])

# Cityblock with median centres: clusters {0,2} and {10,12}.
it = run_source("[idx, C, sumd] = kmeans2([0; 2; 10; 12], 2, "
                "'Distance', 'cityblock');")
assert np.allclose(sorted(it.env["C"].ravel()), [1, 11])
assert np.allclose(sorted(it.env["sumd"].ravel()), [2, 2])

# Explicit starting centres are honoured (single run).
it = run_source("[idx, C] = kmeans2([0; 1; 9; 10], 2, "
                "'Start', [0; 10]);")
assert np.allclose(it.env["C"].ravel(), [0.5, 9.5])
assert np.allclose(it.env["idx"].ravel(), [1, 1, 2, 2])

# Silhouette by hand: s = (b-a)/b with a=0.1.
it = run_source("[s, h] = silhouette([0; 0.1; 5; 5.1], "
                "[1; 1; 2; 2]);")
expected = [(5.05 - 0.1) / 5.05, (4.95 - 0.1) / 4.95,
            (4.95 - 0.1) / 4.95, (5.05 - 0.1) / 5.05]
assert np.allclose(it.env["s"].ravel(), expected)
assert abs(it.env["h"][0, 0] - np.mean(expected)) < 1e-12

# Singleton cluster gets s = 0.
it = run_source("[s, h] = silhouette([0; 0.1; 5], [1; 1; 2]);")
assert it.env["s"][2, 0] == 0.0

expect_error("[idx, C] = kmeans2([0; 1], 3);")       # k > n
expect_error("[idx, C] = kmeans2([0; 1], 0);")
expect_error("[idx, C] = kmeans2([0; 1], 1, 'Replicates', 0);")
expect_error("[s, h] = silhouette([0; 1; 2], [1; 1; 1]);")
expect_error("[s, h] = silhouette([0; 1; 2], [1; 2]);")

print("phase 214: all tests passed")
