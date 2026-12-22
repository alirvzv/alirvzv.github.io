#!/usr/bin/env python3
"""Phase 433 tests: musyn. Exact mu values known by hand."""
import numpy as np

from mr import run_source, EvalError


def val(src, var):
    return run_source(src).env[var]


def num(src, var="x"):
    return float(np.asarray(val(src, var), dtype=float)[0, 0])


def expect_error(src):
    try:
        run_source(src)
    except EvalError:
        return
    raise AssertionError(f"expected EvalError: {src}")


# Two scalar blocks, M = [0 2; 0.5 0]: mu = sqrt(2*0.5) = 1 exactly
# (det(I - Delta M) = 1 - delta1 delta2 * 1).
src = "[ub, lb, info] = musyn([0 2; 0.5 0], [1 1]); "
assert abs(num(src + "x = ub;") - 1.0) < 1e-6
assert abs(num(src + "x = lb;") - 1.0) < 1e-6
# Optimal D balances the off-diagonals: d1/d2 = sqrt(0.5/2) = 0.5.
D = np.asarray(val(src + "x = info.D;", "x"), dtype=float)
assert abs(D[0, 0] / D[1, 1] - 0.5) < 1e-4

# Diagonal M with scalar blocks: mu = max |diag| = 3.
src = "[ub, lb] = musyn(diag([1 -3 2]), [1 1 1]); "
assert abs(num(src + "x = ub;") - 3.0) < 1e-6
assert abs(num(src + "x = lb;") - 3.0) < 1e-6

# One full block: mu = sigma_max.  M = [1 2; 0 1], sigma_max known:
# M'M = [1 2; 2 5], eigenvalues 3 +- sqrt(8).
src = "[ub, lb] = musyn([1 2; 0 1], 2); "
assert abs(num(src + "x = ub;") - np.sqrt(3 + np.sqrt(8))) < 1e-9
assert abs(num(src + "x = lb;") - np.sqrt(3 + np.sqrt(8))) < 1e-9

# Scalar uncertainty: mu = |m|.
src = "[ub, lb] = musyn(2+3i, 1); "
assert abs(num(src + "x = ub;") - np.sqrt(13)) < 1e-9

# Mixed blocks: bounds must bracket and D-scaling must not exceed
# the unscaled sigma_max.
M = np.array([[0.2, 1.5, 0.0], [0.0, 0.1, 2.0], [0.4, 0.0, 0.3]])
src = "[ub, lb, info] = musyn([0.2 1.5 0; 0 0.1 2; 0.4 0 0.3], [2 1]); "
ub, lb = num(src + "x = ub;"), num(src + "x = lb;")
assert 0 < lb <= ub + 1e-9
assert ub <= np.linalg.svd(M, compute_uv=False)[0] + 1e-9
# Verify ub independently from the returned scaling.
D = np.asarray(val(src + "x = info.D;", "x"), dtype=float)
assert abs(np.linalg.svd(D @ M @ np.linalg.inv(D),
                         compute_uv=False)[0] - ub) < 1e-6
assert D[0, 0] == D[1, 1]          # block-scalar structure

expect_error("[ub,lb] = musyn([1 2; 0 1], [1 1 1]);")
expect_error("[ub,lb] = musyn([1 2 3; 0 1 2], [2 1]);")
print("phase 433 musyn: all tests passed")
