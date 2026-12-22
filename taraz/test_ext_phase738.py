#!/usr/bin/env python3
"""Phase 738 tests: graphsignal. Hand-computed path-graph values."""
import numpy as np

from mr import run_source, EvalError


def expect_error(src):
    try:
        run_source(src)
    except EvalError:
        return
    raise AssertionError(f"expected EvalError: {src}")


# Path graph on 3 vertices: Laplacian eigenvalues are 0, 1, 3.
r = run_source("A = [0 1 0; 1 0 1; 0 1 0];"
               "[xhat, U, lambda, xlow, info] = graphsignal([1;1;1], A);")
assert np.allclose(r.env["lambda"].ravel(), [0, 1, 3], atol=1e-12)
# Constant signal: only DC, magnitude sqrt(3); smoothness zero.
assert abs(abs(r.env["xhat"][0, 0]) - np.sqrt(3)) < 1e-12
assert np.allclose(r.env["xhat"][1:, 0], 0, atol=1e-12)
info = r.env["info"].data[0][0]
assert abs(float(info["smoothness"][0, 0])) < 1e-12
assert abs(float(info["dcEnergyRatio"][0, 0]) - 1.0) < 1e-12
# x = [1;0;-1]: x'Lx = (1-0)^2 + (0+1)^2 = 2, total variation = 2.
r = run_source("A = [0 1 0; 1 0 1; 0 1 0];"
               "[xhat, U, lambda, xlow, info] = graphsignal([1;0;-1], A, 0);")
info = r.env["info"].data[0][0]
assert abs(float(info["smoothness"][0, 0]) - 2.0) < 1e-12
assert abs(float(info["totalVariation"][0, 0]) - 2.0) < 1e-12
# Low-pass at cutoff 0 keeps only the mean (here zero).
assert np.allclose(r.env["xlow"], 0, atol=1e-12)
# Parseval: ||xhat|| = ||x||.
assert abs(np.linalg.norm(r.env["xhat"]) - np.sqrt(2)) < 1e-12
expect_error("[a,b,c,d,e] = graphsignal([1;2], [0 1; 0 0]);")
expect_error("[a,b,c,d,e] = graphsignal([1;2;3], eye(2));")
expect_error("[a,b,c,d,e] = graphsignal([1;2], [0 -1; -1 0]);")
print("phase 738 graphsignal: all tests passed")
