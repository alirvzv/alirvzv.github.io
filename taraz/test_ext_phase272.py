#!/usr/bin/env python3
"""Phase 272 tests: polyeig. Hand values + residual checks."""
import numpy as np

from mr import run_source, EvalError


def expect_error(src):
    try:
        run_source(src)
    except EvalError:
        return
    raise AssertionError(f"expected EvalError: {src}")


# Scalar quadratic e^2 - 3e + 2 = 0 -> e = 1, 2.
env = run_source("[X, e] = polyeig(2, -3, 1);").env
assert np.allclose(sorted(env["e"].ravel()), [1, 2], atol=1e-10)
assert np.allclose(np.abs(env["X"].ravel()), 1, atol=1e-10)
# Diagonal quadratic: diag(e^2+2, e^2+3) -> e = +-i sqrt2, +-i sqrt3.
env = run_source("[X, e] = polyeig([2 0; 0 3], zeros(2), eye(2));").env
want = sorted([1j * np.sqrt(2), -1j * np.sqrt(2),
               1j * np.sqrt(3), -1j * np.sqrt(3)],
              key=lambda z: (z.real, z.imag))
got = sorted(env["e"].ravel(), key=lambda z: (z.real, z.imag))
assert np.allclose(got, want, atol=1e-10)
# Residual check on a coupled quadratic problem, computed here
# independently of the implementation.
A0 = np.array([[1.0, 2.0], [0.0, 3.0]])
A1 = np.array([[0.0, 1.0], [1.0, 0.0]])
A2 = np.eye(2)
env = run_source("[X, e] = polyeig([1 2; 0 3], [0 1; 1 0], eye(2));").env
X, e = env["X"], env["e"].ravel()
assert X.shape == (2, 4) and e.shape == (4,)
for j in range(4):
    r = (e[j] ** 2 * A2 + e[j] * A1 + A0) @ X[:, j]
    assert np.linalg.norm(r) < 1e-9
    assert abs(np.linalg.norm(X[:, j]) - 1) < 1e-10
# Linear case k=1: A0 + e A1 with A0=diag(2,3), A1=I -> e=-2,-3.
env = run_source("[X, e] = polyeig([2 0; 0 3], eye(2));").env
assert np.allclose(sorted(env["e"].ravel()), [-3, -2], atol=1e-10)
# Singular leading coefficient: e*diag(1,0) + I -> e=-1 and Inf.
env = run_source("[X, e] = polyeig(eye(2), [1 0; 0 0]);").env
e = env["e"].ravel()
assert np.isinf(e[-1]) and abs(e[0] + 1) < 1e-10
expect_error("[X, e] = polyeig(eye(2));")
expect_error("[X, e] = polyeig(eye(2), eye(3));")
expect_error("[X, e] = polyeig(eye(2), zeros(2));")
print("phase 272 polyeig: all tests passed")
