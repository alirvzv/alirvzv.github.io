#!/usr/bin/env python3
"""Phase 274 tests: condeig / subspace. Hand-computed values."""
import math

import numpy as np

from mr import run_source, EvalError


def expect_error(src):
    try:
        run_source(src)
    except EvalError:
        return
    raise AssertionError(f"expected EvalError: {src}")


def num(src):
    return float(run_source(src).env["x"][0, 0])


# Normal (symmetric) matrix: every condition number is 1.
env = run_source("[V, D, s] = condeig([2 1; 1 2]);").env
assert np.allclose(sorted(np.diag(env["D"])), [1, 3], atol=1e-12)
assert np.allclose(env["s"].ravel(), 1, atol=1e-10)
# A = [1 100; 0 2]: right eigenvectors (1,0) and (100,1)/sqrt(10001);
# left for e=1 is (1,-100)/sqrt(10001), so s = sqrt(10001) for both.
env = run_source("[V, D, s] = condeig([1 100; 0 2]);").env
assert np.allclose(sorted(np.diag(env["D"])), [1, 2], atol=1e-10)
assert np.allclose(env["s"].ravel(), math.sqrt(10001), rtol=1e-9)
# Eigenvector residual, checked independently.
A = np.array([[1.0, 100.0], [0.0, 2.0]])
for i in range(2):
    r = A @ env["V"][:, i] - env["D"][i, i] * env["V"][:, i]
    assert np.linalg.norm(r) < 1e-9
# Defective matrix: condition number blows up (huge or Inf).
env = run_source("[V, D, s] = condeig([1 1; 0 1]);").env
assert np.max(env["s"]) > 1e6
# subspace: angle between e1 and (1,1)/sqrt2 is pi/4.
assert abs(num("x = subspace([1; 0], [1; 1]);") - math.pi / 4) < 1e-12
# Identical spaces (different bases) -> 0; orthogonal -> pi/2.
assert num("x = subspace([1 0; 0 1; 0 0], [1 1; 1 -1; 0 0]);") < 1e-12
assert abs(num("x = subspace([1; 0], [0; 1]);") - math.pi / 2) < 1e-12
# Contained smaller space -> 0.
assert num("x = subspace([1; 1; 0], [1 0; 0 1; 0 0]);") < 1e-12
expect_error("[V, D, s] = condeig([1 2 3; 4 5 6]);")
expect_error("x = subspace([1; 0], [1; 0; 0]);")
expect_error("x = subspace(zeros(2), eye(2));")
print("phase 274 condeig: all tests passed")
