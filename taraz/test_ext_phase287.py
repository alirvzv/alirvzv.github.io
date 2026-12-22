#!/usr/bin/env python3
"""Phase 287 tests: dbscan. Hand-built point sets with known labels."""
import numpy as np

from mr import run_source, EvalError


def val(src, var="x"):
    return np.asarray(run_source(src).env[var], dtype=float)


def num(src, var="x"):
    return float(val(src, var)[0, 0])


def expect_error(src):
    try:
        run_source(src)
    except EvalError:
        return
    raise AssertionError(f"expected EvalError: {src}")


# Two tight triples and one far outlier (the help example).
src = ("[idx, info] = dbscan([0 0; 0.1 0; 0 0.1; 5 5; 5.1 5; "
       "5 5.1; 9 0], 0.5, 3); ")
idx = val(src + "x = idx;").ravel()
assert idx[0] == idx[1] == idx[2] > 0
assert idx[3] == idx[4] == idx[5] > 0
assert idx[0] != idx[3]
assert idx[6] == -1
assert num(src + "x = info.nClusters;") == 2
assert num(src + "x = info.nNoise;") == 1
assert val(src + "x = info.clusterSizes;").ravel().tolist() == [3, 3]
assert val(src + "x = info.corePoints;").ravel().tolist() == \
    [1, 1, 1, 1, 1, 1, 0]

# Chaining: points 0.4 apart on a line, eps 0.5, minpts 2 -> one
# elongated cluster spanning 4 units (k-means would split it).
line = "; ".join(f"{0.4 * i} 0" for i in range(11))
src2 = f"[idx, info] = dbscan([{line}], 0.5, 2); "
assert num(src2 + "x = info.nClusters;") == 1
assert num(src2 + "x = info.nNoise;") == 0

# Border point: reachable from a core point but not core itself.
# Core square (minpts 4) plus a point within eps of one corner only.
src3 = ("[idx, info] = dbscan([0 0; 0.2 0; 0 0.2; 0.2 0.2; "
        "-0.45 0], 0.5, 4); ")
idx3 = val(src3 + "x = idx;").ravel()
assert len(set(idx3.tolist())) == 1 and idx3[0] > 0
assert val(src3 + "x = info.corePoints;").ravel().tolist() == \
    [1, 1, 1, 1, 0]

# minpts 1: every point is core; isolated points form own clusters.
src4 = "[idx, info] = dbscan([0 0; 10 0; 20 0], 1, 1); "
assert num(src4 + "x = info.nClusters;") == 3
assert num(src4 + "x = info.nNoise;") == 0

# Cityblock vs euclidean: diagonal neighbours at (0.4,0.4): euclidean
# distance 0.566 > 0.5 (noise), cityblock 0.8 > 0.5 too; use eps 0.6:
# euclidean links them, cityblock does not.
pts = "[0 0; 0.4 0.4; 0.8 0.8]"
assert num(f"[idx, info] = dbscan({pts}, 0.6, 2); "
           "x = info.nClusters;") == 1
assert num(f"[idx, info] = dbscan({pts}, 0.6, 2, 'Distance', "
           "'cityblock'); x = info.nNoise;") == 3

# Cosine: same direction clusters regardless of magnitude.
src5 = ("[idx, info] = dbscan([1 0; 5 0; 0 1; 0 3], 0.1, 2, "
        "'Distance', 'cosine'); ")
assert num(src5 + "x = info.nClusters;") == 2

expect_error("[idx, info] = dbscan([0 0; 1 1], -1, 2);")
expect_error("[idx, info] = dbscan([0 0; 1 1], 1, 0);")
expect_error("[idx, info] = dbscan([0 0; 1 1], 1, 2.5);")
expect_error("[idx, info] = dbscan([0 0; 1 1], 1, 2, "
             "'Distance', 'x');")
expect_error("[idx, info] = dbscan([0 0; 1 1], 1, 2, "
             "'Distance', 'cosine');")  # zero vector
print("phase 287 dbscan: all tests passed")
