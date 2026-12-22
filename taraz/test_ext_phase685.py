#!/usr/bin/env python3
"""Phase 685 tests: attention2. Hand-computed weights: uniform, causal and two-head cases."""
import numpy as np

from mr import run_source, EvalError


def val(src, var):
    return run_source(src).env[var]


def num(src, var="x"):
    return float(val(src, var)[0, 0])


def lit(A):
    A = np.asarray(A, dtype=float)
    if A.ndim == 1:
        A = A.reshape(-1, 1)
    rows = [" ".join(repr(float(v)) for v in row) for row in A]
    return "[" + "; ".join(rows) + "]"


def expect_error(src):
    try:
        run_source(src)
    except EvalError:
        return
    raise AssertionError(f"expected EvalError: {src}")


# Zero Q and K: every weight is 1/3, out rows are the mean of V.
src = ("[out, w, info] = attention2(zeros(2, 2), zeros(3, 2), "
       "[1 0; 0 1; 1 1]); ")
assert np.allclose(val(src, "w"), 1.0 / 3.0)
assert np.allclose(val(src, "out"),
                   np.array([[2 / 3, 2 / 3], [2 / 3, 2 / 3]]))
ent = val(src + "x = info.entropy;", "x").ravel()
assert abs(ent[0] - np.log(3)) < 1e-12
# Causal mask with zero Q, K: row t averages the first t values.
src = ("[out, w, info] = attention2(zeros(3, 2), zeros(3, 2), "
       "[1 0; 0 1; 1 1], 'Mask', 'causal'); ")
expected_w = np.array([[1, 0, 0],
                       [0.5, 0.5, 0],
                       [1 / 3, 1 / 3, 1 / 3]])
assert np.allclose(val(src, "w"), expected_w)
assert np.allclose(val(src, "out"), expected_w
                   @ np.array([[1, 0], [0, 1], [1, 1]], float))
# General case recomputed independently from the definition.
rng = np.random.default_rng(43)
Q = rng.normal(size=(4, 6))
K = rng.normal(size=(5, 6))
V = rng.normal(size=(5, 6))
src = (f"[out, w, info] = attention2({lit(Q)}, {lit(K)}, {lit(V)}, "
       "'Heads', 3); ")
weights = val(src, "w")
assert weights.shape == (12, 5)
outs = []
for head in range(3):
    lo, hi = head * 2, head * 2 + 2
    scores = Q[:, lo:hi] @ K[:, lo:hi].T / np.sqrt(2)
    e = np.exp(scores - scores.max(axis=1, keepdims=True))
    wh = e / e.sum(axis=1, keepdims=True)
    assert np.allclose(weights[head * 4:(head + 1) * 4], wh)
    outs.append(wh @ V[:, lo:hi])
assert np.allclose(val(src, "out"), np.hstack(outs))
assert num(src + "x = info.headDim;") == 2
# Explicit binary mask equals the causal spelling.
src = ("[out, w, info] = attention2(zeros(2, 2), zeros(2, 2), "
       "[1 2; 3 4], 'Mask', [1 0; 1 1]); ")
assert np.allclose(val(src, "w"), [[1, 0], [0.5, 0.5]])
expect_error("attention2(zeros(2, 5), zeros(2, 5), zeros(2, 5), "
             "'Heads', 2);")
expect_error("attention2(zeros(2, 2), zeros(3, 2), zeros(2, 2));")
expect_error("attention2(zeros(2, 2), zeros(2, 2), zeros(2, 2), "
             "'Mask', [0 0; 1 1]);")
expect_error("attention2(zeros(2, 2), zeros(2, 2), zeros(2, 2), "
             "'Mask', 'bogus');")
print("phase 685 attention2: all tests passed")
