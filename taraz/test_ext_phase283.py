#!/usr/bin/env python3
"""Phase 283 tests: qrupdate / cholupdate. Reconstruction identities."""
import numpy as np

from mr import run_source, EvalError


def expect_error(src):
    try:
        run_source(src)
    except EvalError:
        return
    raise AssertionError(f"expected EvalError: {src}")


def lit(M):
    return "[" + "; ".join(" ".join(f"{v:.17g}" for v in row)
                            for row in np.atleast_2d(M)) + "]"


rng = np.random.default_rng(11)
# Square QR update.
A = rng.standard_normal((5, 5))
u, v = rng.standard_normal(5), rng.standard_normal(5)
src = (f"A = {lit(A)}; [Q, R] = qr(A); "
       f"[Q1, R1] = qrupdate(Q, R, {lit(u.reshape(-1,1))}, "
       f"{lit(v.reshape(-1,1))});")
env = run_source(src).env
Q1, R1 = env["Q1"], env["R1"]
assert np.allclose(Q1 @ R1, A + np.outer(u, v), atol=1e-10)
assert np.allclose(Q1.T @ Q1, np.eye(5), atol=1e-10)
assert np.allclose(np.tril(R1, -1), 0, atol=1e-12)
# Economy QR update (m > n): build Q,R here, feed literals.
A = rng.standard_normal((7, 4))
Q, R = np.linalg.qr(A, mode="reduced")
u, v = rng.standard_normal(7), rng.standard_normal(4)
src = (f"[Q1, R1] = qrupdate({lit(Q)}, {lit(R)}, "
       f"{lit(u.reshape(-1,1))}, {lit(v.reshape(-1,1))});")
env = run_source(src).env
Q1, R1 = env["Q1"], env["R1"]
assert Q1.shape == (7, 4) and R1.shape == (4, 4)
assert np.allclose(Q1 @ R1, A + np.outer(u, v), atol=1e-10)
assert np.allclose(Q1.T @ Q1, np.eye(4), atol=1e-10)
# cholupdate '+': R1'R1 = A + x x'.
M = np.array([[4.0, 1.0], [1.0, 3.0]])
x = np.array([1.0, -2.0])
env = run_source(
    f"R = chol({lit(M)}); R1 = cholupdate(R, {lit(x.reshape(-1,1))}, '+');"
).env
assert np.allclose(env["R1"].T @ env["R1"], M + np.outer(x, x),
                   atol=1e-12)
assert np.allclose(np.tril(env["R1"], -1), 0, atol=1e-14)
# cholupdate '-' inverts the update.
env = run_source(
    f"R = chol({lit(M + np.outer(x, x))}); "
    f"R1 = cholupdate(R, {lit(x.reshape(-1,1))}, '-');").env
assert np.allclose(env["R1"].T @ env["R1"], M, atol=1e-12)
# Downdate that destroys definiteness errors.
expect_error("R = chol(eye(2)); R1 = cholupdate(R, [2; 0], '-');")
expect_error("[Q1, R1] = qrupdate(eye(2), eye(2), [1; 0; 0], [1; 0]);")
expect_error("R1 = cholupdate([1 0; 1 1], [1; 0], '+');")
print("phase 283 rankone: all tests passed")
