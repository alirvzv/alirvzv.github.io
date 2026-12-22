#!/usr/bin/env python3
"""Phase 431 tests: mpc. Independent references: dlqr gain, bounds."""
import numpy as np
from scipy.linalg import solve_discrete_are

from mr import run_source, EvalError


def val(src, var):
    return run_source(src).env[var]


def num(src, var="x"):
    return float(np.asarray(val(src, var), dtype=float)[0, 0])


def expect_error(src):
    try:
        run_source(src)
    except EvalError:
        return
    raise AssertionError(f"expected EvalError: {src}")


# Unconstrained MPC first move must equal the dlqr move -K x0,
# K computed here independently from the DARE.
A = np.array([[1.0, 1.0], [0.0, 1.0]])
B = np.array([[0.5], [1.0]])
Q, R = np.eye(2), np.array([[0.1]])
P = solve_discrete_are(A, B, Q, R)
K = np.linalg.solve(R + B.T @ P @ B, B.T @ P @ A)
x0 = np.array([2.0, 0.0])
src = ("[U, X, info] = mpc([1 1; 0 1], [0.5; 1], [2; 0], eye(2), "
       "0.1, 10, -1e6, 1e6, 1); ")
assert abs(num(src + "x = U(1);") - float(-K @ x0)) < 1e-8
# Terminal P reported equals the independent DARE solution.
Pgot = np.asarray(val(src + "x = info.terminalP;", "x"), dtype=float)
assert np.max(np.abs(Pgot - P)) < 1e-8

# Constrained run: bounds respected at every step, state regulated.
src2 = ("[U, X, info] = mpc([1 1; 0 1], [0.5; 1], [2; 0], eye(2), "
        "0.1, 10, -1, 1, 40); ")
U = np.asarray(val(src2 + "x = U;", "x"), dtype=float)
X = np.asarray(val(src2 + "x = X;", "x"), dtype=float)
assert U.shape == (40, 1) and X.shape == (41, 2)
assert np.all(U >= -1 - 1e-9) and np.all(U <= 1 + 1e-9)
assert abs(U[0, 0] + 1.0) < 1e-9          # first move saturates
assert num(src2 + "x = info.activeSteps;") >= 1
assert np.linalg.norm(X[-1]) < 1e-3        # regulated to origin
# Dynamics consistency of the returned trajectory.
for k in range(40):
    assert np.max(np.abs(X[k + 1] - (A @ X[k] + B[:, 0] * U[k, 0]))) < 1e-12
# Cost is the hand sum of stage costs.
cost = sum(float(X[k] @ Q @ X[k] + 0.1 * U[k, 0] ** 2) for k in range(40))
assert abs(num(src2 + "x = info.cost;") - cost) < 1e-9

# Scalar hand case: x+ = 0.5 x + u, Q = R = 1, x0 = 1, no bounds.
# DARE: P = 0.25 P - (0.5 P)^2/(1+P) + 1 -> solve independently.
Ps = solve_discrete_are(np.array([[0.5]]), np.array([[1.0]]),
                        np.array([[1.0]]), np.array([[1.0]]))
Ks = 0.5 * Ps[0, 0] / (1 + Ps[0, 0])
src3 = "[U, X] = mpc(0.5, 1, 1, 1, 1, 8, -10, 10, 3); "
assert abs(num(src3 + "x = U(1);") + Ks) < 1e-9
assert abs(num(src3 + "x = X(2);") - (0.5 - Ks)) < 1e-9

expect_error("[U,X] = mpc([1 1;0 1], [0.5;1], [2;0], eye(2), -1, 10, -1, 1, 5);")
expect_error("[U,X] = mpc([1 1;0 1], [0.5;1], [2;0], eye(2), 0.1, 10, 2, 1, 5);")
expect_error("[U,X] = mpc([1 1;0 1], [0.5;1], [2;0], eye(3), 0.1, 10, -1, 1, 5);")
print("phase 431 mpc: all tests passed")
