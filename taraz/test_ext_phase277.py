#!/usr/bin/env python3
"""Phase 277 tests: lsqr vs numpy lstsq (independent reference)."""
import numpy as np

from mr import run_source, EvalError


def expect_error(src):
    try:
        run_source(src)
    except EvalError:
        return
    raise AssertionError(f"expected EvalError: {src}")


rng = np.random.default_rng(7)
A = rng.standard_normal((30, 12))
x_true = rng.standard_normal(12)
b = A @ x_true + 0.01 * rng.standard_normal(30)
# Embed the same system through mr literals via a script built here.
def lit(M):
    return "[" + "; ".join(" ".join(f"{v:.17g}" for v in row)
                            for row in np.atleast_2d(M)) + "]"


src = (f"A = {lit(A)}; b = {lit(b.reshape(-1, 1))}; "
       "[x, flag, relres, iter, resvec] = lsqr(A, b, 1e-12, 100);")
env = run_source(src).env
want, *_ = np.linalg.lstsq(A, b, rcond=None)
assert env["flag"][0, 0] == 0
assert np.allclose(env["x"].ravel(), want, atol=1e-8)
assert env["relres"][0, 0] < 0.01
assert env["resvec"][-1, 0] <= env["resvec"][0, 0]
# Consistent square system: exact solution.
env = run_source("[x, flag] = lsqr([2 1; 1 3], [5; 10], 1e-12, 50);").env
assert np.allclose(env["x"].ravel(), [1, 3], atol=1e-10)
# Damped: min ||Ax-b||^2 + damp^2||x||^2 vs augmented lstsq.
damp = 0.5
src = (f"A = {lit(A)}; b = {lit(b.reshape(-1, 1))}; "
       f"[x, flag] = lsqr(A, b, 1e-12, 200, [], [], [], {damp});")
env = run_source(src).env
Aa = np.vstack([A, damp * np.eye(12)])
ba = np.concatenate([b, np.zeros(12)])
want, *_ = np.linalg.lstsq(Aa, ba, rcond=None)
assert np.allclose(env["x"].ravel(), want, atol=1e-8)
# Rank-deficient consistent system: minimum-norm solution.
env = run_source(
    "[x, flag] = lsqr([1 1; 2 2; 3 3], [2; 4; 6], 1e-12, 50);").env
assert np.allclose(env["x"].ravel(), [1, 1], atol=1e-9)
# Function-handle operator: diagonal diag(2,3) is its own transpose,
# so one branch serves both modes; b = [2;9] gives x = [1;3].
env = run_source(
    "[x, flag] = lsqr(@(v, mode) [2*v(1); 3*v(2)], [2; 9], "
    "1e-12, 50);").env
assert np.allclose(env["x"].ravel(), [1, 3], atol=1e-10)
# maxit=1 on a hard system reports flag 1.
src = (f"A = {lit(A)}; b = {lit(b.reshape(-1, 1))}; "
       "[x, flag, relres, iter] = lsqr(A, b, 1e-14, 1);")
env = run_source(src).env
assert env["flag"][0, 0] == 1 and env["iter"][0, 0] == 1
expect_error("[x, f] = lsqr([1 2; 3 4], [1; 2; 3]);")
expect_error("[x, f] = lsqr([1 2; 3 4], [1; 2], -1);")
print("phase 277 lsqr: all tests passed")
