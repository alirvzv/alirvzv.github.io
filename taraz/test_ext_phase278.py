#!/usr/bin/env python3
"""Phase 278 tests: ichol. Exactness/pattern/row-sum properties."""
import numpy as np

from mr import run_source, EvalError


def expect_error(src):
    try:
        run_source(src)
    except EvalError:
        return
    raise AssertionError(f"expected EvalError: {src}")


# Tridiagonal: IC(0) is exact.
A = np.array([[4.0, 1, 0], [1, 4, 1], [0, 1, 4]])
L = run_source("L = ichol([4 1 0; 1 4 1; 0 1 4]);").env["L"]
assert np.allclose(L @ L.T, A, atol=1e-12)
assert np.allclose(L, np.linalg.cholesky(A), atol=1e-12)
# 2-D Poisson 5-point Laplacian on 4x4 grid: pattern preserved,
# approximation strictly better than diagonal, worse than exact.
n = 4
T = 2 * np.eye(n) - np.eye(n, k=1) - np.eye(n, k=-1)
P = np.kron(np.eye(n), T) + np.kron(T, np.eye(n))
lit = "[" + "; ".join(" ".join(f"{v:g}" for v in row) for row in P) + "]"
L = run_source(f"L = ichol({lit});").env["L"]
assert np.all((L != 0) <= (np.tril(P) != 0))
err_ic = np.linalg.norm(L @ L.T - P)
assert 0 < err_ic < np.linalg.norm(np.diag(np.diag(P)) - P)
# ICT with droptol 0 is the exact Cholesky factor.
L = run_source(
    f"L = ichol({lit}, struct('type', 'ict', 'droptol', 0));").env["L"]
assert np.allclose(L @ L.T, P, atol=1e-10)
# ICT with a large droptol keeps fewer nonzeros than droptol 0.
L2 = run_source(
    f"L = ichol({lit}, struct('type', 'ict', 'droptol', 0.5));").env["L"]
assert np.count_nonzero(L2) < np.count_nonzero(L)
# Modified IC preserves row sums: (L L') e = A e for the Poisson
# matrix (an M-matrix), up to rounding.
Lm = run_source(
    f"L = ichol({lit}, struct('michol', 'on'));").env["L"]
e = np.ones(n * n)
assert np.allclose(Lm @ Lm.T @ e, P @ e, atol=1e-9)
# diagcomp rescues an indefinite-but-shiftable matrix.
L = run_source(
    "L = ichol([1 2; 2 1], struct('diagcomp', 3));").env["L"]
assert np.allclose(L @ L.T, [[4, 2], [2, 4]], atol=1e-12)
expect_error("L = ichol([1 2; 2 1]);")
expect_error("L = ichol([1 2; 0 1]);")
expect_error("L = ichol(eye(2), struct('type', 'xyz'));")
print("phase 278 ichol: all tests passed")
