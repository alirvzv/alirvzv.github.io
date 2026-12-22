#!/usr/bin/env python3
"""Phase 443 tests: gain_scheduling. Gains checked against CARE."""
import numpy as np
from scipy.linalg import solve_continuous_are

from mr import run_source, EvalError


def val(src, var):
    return run_source(src).env[var]


def expect_error(src):
    try:
        run_source(src)
    except EvalError:
        return
    raise AssertionError(f"expected EvalError: {src}")


# Oscillator with stiffness 1+3*rho, rho sweeping 0..1 sinusoidally.
src = ("[t, x, u, Kg] = gain_scheduling([0 1; -1 -0.1], [0 0; -3 0], "
       "[0; 1], eye(2), 1, [0 0.5 1], "
       "0.5 + 0.5*sin(linspace(0, 6, 50)), 10); ")
Kg = np.asarray(val(src + "q = Kg;", "q"), dtype=float)
x = np.asarray(val(src + "q = x;", "q"), dtype=float)
u = np.asarray(val(src + "q = u;", "q"), dtype=float)
assert Kg.shape == (3, 2)
A0 = np.array([[0.0, 1.0], [-1.0, -0.1]])
A1 = np.array([[0.0, 0.0], [-3.0, 0.0]])
B = np.array([[0.0], [1.0]])
for j, rho in enumerate([0.0, 0.5, 1.0]):
    P = solve_continuous_are(A0 + rho * A1, B, np.eye(2),
                             np.array([[1.0]]))
    K = (B.T @ P).ravel()
    assert np.max(np.abs(Kg[j] - K)) < 1e-9
    # Each frozen closed loop is stable.
    assert np.max(np.linalg.eigvals(A0 + rho * A1 - B @ K[None, :]).real) < 0
# Scheduled loop regulates despite the moving parameter.
assert np.linalg.norm(x[0] - np.ones(2)) < 1e-12
assert np.linalg.norm(x[-1]) < 0.01
assert np.all(np.isfinite(u))

# Constant rho at a grid point: u(0) = -K(rho) ones by hand.
src = ("[t, x, u, Kg] = gain_scheduling([0 1; -1 -0.1], [0 0; -3 0], "
       "[0; 1], eye(2), 1, [0 0.5 1], [0.5 0.5], 5); ")
u = np.asarray(val(src + "q = u;", "q"), dtype=float).ravel()
Kg = np.asarray(val(src + "q = Kg;", "q"), dtype=float)
assert abs(u[0] + np.sum(Kg[1])) < 1e-12
# Midpoint rho=0.25 interpolates gains: u(0) = -mean(K0,K1).ones.
src = ("[t, x, u, Kg] = gain_scheduling([0 1; -1 -0.1], [0 0; -3 0], "
       "[0; 1], eye(2), 1, [0 0.5 1], [0.25 0.25], 5); ")
u = np.asarray(val(src + "q = u;", "q"), dtype=float).ravel()
assert abs(u[0] + np.sum((Kg[0] + Kg[1]) / 2)) < 1e-12

expect_error("[t,x,u,K] = gain_scheduling([0 1;-1 -0.1], [0 0;-3 0], [0;1], eye(2), 1, [1 0.5 0], [0 1], 5);")
expect_error("[t,x,u,K] = gain_scheduling([0 1;-1 -0.1], [0 0;-3], [0;1], eye(2), 1, [0 1], [0 1], 5);")
print("phase 443 gain_scheduling: all tests passed")
