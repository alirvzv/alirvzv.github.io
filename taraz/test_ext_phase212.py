#!/usr/bin/env python3
"""Phase 212 tests: lscov (GLS with known covariance)."""
import numpy as np

from mr import run_source, EvalError


def expect_error(src):
    try:
        run_source(src)
    except EvalError:
        return
    raise AssertionError(f"expected EvalError: {src}")


# Hand-computed: weights 1, 1, 1/4 on (0,1), (1,2), (2,2).
# Normal equations [[2.25,1.5],[1.5,2]] x = [3.5;3] -> x=[10/9;2/3],
# weighted residual SS = 1/9, dof = 1, mse = 1/9,
# S = (1/9) * inv([[2.25,1.5],[1.5,2]]) = [[8/81,-2/27],[-2/27,1/9]].
it = run_source("[x, stdx, mse, S] = lscov([1 0; 1 1; 1 2], "
                "[1; 2; 2], diag([1 1 4]));")
assert np.allclose(it.env["x"], [[10 / 9], [2 / 3]])
assert abs(it.env["mse"][0, 0] - 1 / 9) < 1e-12
assert np.allclose(it.env["S"], [[8 / 81, -2 / 27], [-2 / 27, 1 / 9]])
assert np.allclose(it.env["stdx"],
                   [[np.sqrt(8) / 9], [1 / 3]])

# Vector V means diagonal variances: identical result.
it2 = run_source("[x, stdx, mse, S] = lscov([1 0; 1 1; 1 2], "
                 "[1; 2; 2], [1; 1; 4]);")
assert np.allclose(it2.env["x"], it.env["x"])
assert np.allclose(it2.env["S"], it.env["S"])

# 'orth' agrees with 'chol' on a correlated covariance, and both
# match the textbook GLS formula computed independently here.
A = np.array([[1.0, 0], [1, 1], [1, 2], [1, 3]])
b = np.array([1.0, 2.1, 2.9, 4.2])
V = np.array([[2.0, 0.5, 0, 0], [0.5, 1, 0.3, 0],
              [0, 0.3, 1, 0.2], [0, 0, 0.2, 3]])
vinv = np.linalg.inv(V)
x_ref = np.linalg.solve(A.T @ vinv @ A, A.T @ vinv @ b)
src = ("A = [1 0; 1 1; 1 2; 1 3]; b = [1; 2.1; 2.9; 4.2]; "
       "V = [2 0.5 0 0; 0.5 1 0.3 0; 0 0.3 1 0.2; 0 0 0.2 3]; ")
for alg in ("", ", 'orth'"):
    it3 = run_source(src + f"[x, stdx, mse, S] = lscov(A, b, V{alg});")
    assert np.allclose(it3.env["x"].ravel(), x_ref, atol=1e-10)
    resid = b - A @ x_ref
    mse_ref = resid @ vinv @ resid / 2
    assert abs(it3.env["mse"][0, 0] - mse_ref) < 1e-10
    assert np.allclose(it3.env["S"],
                       mse_ref * np.linalg.inv(A.T @ vinv @ A),
                       atol=1e-10)

# No V: ordinary least squares. Line through (0,1),(1,2),(2,2):
# slope 1/2, intercept 7/6 (hand-computed normal equations).
it4 = run_source("x = lscov([1 0; 1 1; 1 2], [1; 2; 2]);")
assert np.allclose(it4.env["x"], [[7 / 6], [0.5]])

# Exact fit: mse = 0 and stdx = 0.
it5 = run_source("[x, stdx, mse] = lscov([1 0; 1 1; 1 2], "
                 "[1; 3; 5], eye(3));")
assert np.allclose(it5.env["x"], [[1], [2]])
assert it5.env["mse"][0, 0] < 1e-24
assert np.allclose(it5.env["stdx"], 0, atol=1e-12)

expect_error("x = lscov([1 0; 1 1], [1; 2; 3], eye(2));")
expect_error("x = lscov([1; 1], [1; 2], [1 2; 2 1]);")  # indefinite V
expect_error("x = lscov([1; 1], [1; 2], [1; -1]);")     # negative var
expect_error("x = lscov([1; 1], [1; 2], eye(2), 'qr');")

print("phase 212: all tests passed")
