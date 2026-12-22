#!/usr/bin/env python3
"""Phase 276 tests: gsvd. Identities + hand generalized singular values."""
import numpy as np
from scipy import linalg

from mr import run_source, EvalError


def expect_error(src):
    try:
        run_source(src)
    except EvalError:
        return
    raise AssertionError(f"expected EvalError: {src}")


def check(A, B, src):
    env = run_source(src).env
    U, V, X, C, S = (env[k] for k in "UVXCS")
    m, n = A.shape
    p = B.shape[0]
    assert U.shape == (m, m) and V.shape == (p, p) and X.shape == (n, n)
    assert C.shape == (m, n) and S.shape == (p, n)
    assert np.allclose(U.T @ U, np.eye(m), atol=1e-10)
    assert np.allclose(V.T @ V, np.eye(p), atol=1e-10)
    assert np.allclose(A @ X, U @ C, atol=1e-9)
    assert np.allclose(B @ X, V @ S, atol=1e-9)
    c = np.array([C[i, i] if i < m else 0.0 for i in range(n)])
    s = np.array([S[i, i] if i < p else 0.0 for i in range(n)])
    assert np.all(c >= 0) and np.all(s >= 0)
    assert np.allclose(c ** 2 + s ** 2, 1, atol=1e-10)
    return c, s


# A = diag(3,1), B = I: generalized singular values 3 and 1,
# so (c,s) pairs are (3,1)/sqrt10 and (1,1)/sqrt2 in some order.
c, s = check(np.diag([3.0, 1.0]), np.eye(2),
             "[U, V, X, C, S] = gsvd([3 0; 0 1], eye(2));")
assert np.allclose(sorted(c / s), [1, 3], atol=1e-10)
# Rectangular: A 3x2, B 2x2.  Generalized singular values squared are
# eigenvalues of (A'A, B'B) -- computed here with scipy directly.
A = np.array([[1.0, 2.0], [0.0, 1.0], [1.0, 0.0]])
B = np.array([[2.0, 0.0], [0.0, 1.0]])
c, s = check(A, B, "[U, V, X, C, S] = gsvd([1 2; 0 1; 1 0], "
                   "[2 0; 0 1]);")
want = np.sqrt(sorted(linalg.eigvalsh(A.T @ A, B.T @ B)))
assert np.allclose(sorted(c / s), want, atol=1e-9)
# Wide A (m < n) with B = I: one generalized singular value is 0.
A = np.array([[1.0, 0.0, 0.0], [0.0, 2.0, 0.0]])
c, s = check(A, np.eye(3),
             "[U, V, X, C, S] = gsvd([1 0 0; 0 2 0], eye(3));")
assert np.allclose(sorted(c / s), [0, 1, 2], atol=1e-9)
expect_error("[U, V, X, C, S] = gsvd([1 1; 1 1], [1 1; 1 1]);")
expect_error("[U, V, X, C, S] = gsvd(eye(2), eye(3));")
print("phase 276 gsvd: all tests passed")
