#!/usr/bin/env python3
"""Phase 313 tests: kalmd, estim. Scalar closed form."""
import math

import numpy as np

from mr import run_source, EvalError


def val(src, var="x"):
    return run_source(src).env[var]


def num(src, var="x"):
    return float(val(src, var)[0, 0])


def expect_error(src):
    try:
        run_source(src)
    except EvalError:
        return
    raise AssertionError(f"expected EvalError: {src}")

# Scalar A=0.9, C=1, Q=0.1, R=1: P solves
# P = A^2 P - A^2 P^2/(P+1) + Q -> quadratic, solve directly.
A, Q, R = 0.9, 0.1, 1.0
# (P-Q)(P+1) = A^2 P  ->  P^2 + (1-Q-A^2) P - Q = 0
bq = 1 - Q - A ** 2
P_ref = (-bq + math.sqrt(bq ** 2 + 4 * Q)) / 2
M_ref = P_ref / (P_ref + R)
L_ref = A * M_ref
src = "[L, P, M] = kalmd(0.9, 1, 0.1, 1); "
assert abs(num(src + "x = P;") - P_ref) < 1e-12
assert abs(num(src + "x = M;") - M_ref) < 1e-12
assert abs(num(src + "x = L;") - L_ref) < 1e-12
# Estimator pole A-L inside unit circle; Riccati residual 0.
assert abs(A - L_ref) < 1
# 2-state: residual of the DARE and stability of A-LC.
src = ("A = [0.9 0.1; 0 0.8]; C = [1 0]; "
       "[L, P, M] = kalmd(A, C, eye(2)*0.01, 0.5); x = P;")
P = val(src)
src = ("A = [0.9 0.1; 0 0.8]; C = [1 0]; "
       "[L, P, M] = kalmd(A, C, eye(2)*0.01, 0.5); x = L;")
L = val(src)
Am = np.array([[0.9, 0.1], [0, 0.8]])
Cm = np.array([[1.0, 0]])
resid = (Am @ P @ Am.T
         - Am @ P @ Cm.T @ np.linalg.solve(
             Cm @ P @ Cm.T + 0.5, Cm @ P @ Am.T)
         + 0.01 * np.eye(2) - P)
assert np.max(np.abs(resid)) < 1e-10
assert np.all(np.abs(np.linalg.eigvals(Am - L @ Cm)) < 1)
# Larger measurement noise -> smaller gain.
l_small_r = num("[L, P, M] = kalmd(0.9, 1, 0.1, 0.01); x = L;")
l_big_r = num("[L, P, M] = kalmd(0.9, 1, 0.1, 100); x = L;")
assert l_small_r > l_big_r > 0

# estim assembles Ae=A-LC, Be=[B L], Ce=I, De=0.
src = ("[Ae, Be, Ce, De] = estim([0.9 0; 0 0.8], [1; 0], "
       "[1 0], [0.3; 0.1]); x = Ae;")
assert np.allclose(val(src), [[0.6, 0], [-0.1, 0.8]])
src = ("[Ae, Be, Ce, De] = estim([0.9 0; 0 0.8], [1; 0], "
       "[1 0], [0.3; 0.1]); x = Be;")
assert np.allclose(val(src), [[1, 0.3], [0, 0.1]])
src = ("[Ae, Be, Ce, De] = estim([0.9 0; 0 0.8], [1; 0], "
       "[1 0], [0.3; 0.1]); x = [Ce De];")
assert np.allclose(val(src), [[1, 0, 0, 0], [0, 1, 0, 0]])

expect_error("[L, P, M] = kalmd(0.9, 1, 0.1, -1);")
expect_error("[L, P, M] = kalmd([0.9 0; 0 0.8], [0 0], "
             "eye(2), 1);")
expect_error("[Ae, Be, Ce, De] = estim(0.9, 1, 1, [0.3 0.1]);")
print("phase 313 kalmd/estim: all tests passed")
