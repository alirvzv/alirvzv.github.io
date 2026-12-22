#!/usr/bin/env python3
"""Phase 314 tests: lqg, dlqr. Scalar closed forms."""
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

# dlqr scalar A=B=Q=R=1: S = 1 + S - S^2/(1+S) -> S^2 = 1+S
# -> S = (1+sqrt(5))/2, K = S/(1+S) = 0.618..., e = 1-K.
S_ref = (1 + math.sqrt(5)) / 2
K_ref = S_ref / (1 + S_ref)
src = "[K, S, e] = dlqr(1, 1, 1, 1); "
assert abs(num(src + "x = S;") - S_ref) < 1e-12
assert abs(num(src + "x = K;") - K_ref) < 1e-12
assert abs(num(src + "x = e;") - (1 - K_ref)) < 1e-12
# Cross term N: cost x^2+u^2+2*0.5*x*u, A=0,B=1.
# DARE: S = Q - N^2/(R+S) = 1 - 0.25/(1+S) -> S^2 = 0.75,
# K = N/(R+S).
src = "[K, S, e] = dlqr(0, 1, 1, 1, 0.5); "
assert abs(num(src + "x = S;") - math.sqrt(0.75)) < 1e-12
assert abs(num(src + "x = K;")
           - 0.5 / (1 + math.sqrt(0.75))) < 1e-12
# 2-state dlqr: DARE residual and poles inside unit circle.
src = ("A = [1 1; 0 1]; B = [0.5; 1]; "
       "[K, S, e] = dlqr(A, B, eye(2), 1); x = S;")
S = val(src)
src = ("A = [1 1; 0 1]; B = [0.5; 1]; "
       "[K, S, e] = dlqr(A, B, eye(2), 1); x = K;")
K = val(src)
Am = np.array([[1.0, 1], [0, 1]])
Bm = np.array([[0.5], [1]])
resid = (Am.T @ S @ Am - Am.T @ S @ Bm @ np.linalg.solve(
    1 + Bm.T @ S @ Bm, Bm.T @ S @ Am) + np.eye(2) - S)
assert np.max(np.abs(resid)) < 1e-10
assert np.all(np.abs(np.linalg.eigvals(Am - Bm @ K)) < 1)

# lqg scalar A=0,B=C=Q=R=Qn=Rn=1: CARE S^2=1 -> K=1, L=1,
# Ac = -2, Bc = 1, Cc = -1. Separation: closed-loop poles
# {-1 (A-BK), -1 (A-LC)}.
src = "[K, L, Ac, Bc, Cc] = lqg(0, 1, 1, 1, 1, 1, 1); "
assert abs(num(src + "x = K;") - 1) < 1e-12
assert abs(num(src + "x = L;") - 1) < 1e-12
assert abs(num(src + "x = Ac;") + 2) < 1e-12
assert abs(num(src + "x = Bc;") - 1) < 1e-12
assert abs(num(src + "x = Cc;") + 1) < 1e-12
# 2-state lqg: separation principle -- eigenvalues of the
# full closed loop [[A, -BK],[LC, Ac]] equal eig(A-BK) U
# eig(A-LC).
base = ("A = [0 1; -2 -3]; B = [0; 1]; C = [1 0]; "
        "[K, L, Ac, Bc, Cc] = lqg(A, B, C, eye(2), 1, "
        "eye(2), 1); ")
K = val(base + "x = K;")
L = val(base + "x = L;")
Ac = val(base + "x = Ac;")
Am = np.array([[0.0, 1], [-2, -3]])
Bm = np.array([[0.0], [1]])
Cm = np.array([[1.0, 0]])
full = np.block([[Am, -Bm @ K], [L @ Cm, Ac]])
ev_full = sorted(np.linalg.eigvals(full),
                 key=lambda z: (z.real, z.imag))
ev_sep = sorted(np.concatenate(
    [np.linalg.eigvals(Am - Bm @ K),
     np.linalg.eigvals(Am - L @ Cm)]),
    key=lambda z: (z.real, z.imag))
assert np.allclose(ev_full, ev_sep, atol=1e-9)
assert np.all(np.array(ev_full).real < 0)

expect_error("[K, S, e] = dlqr(1, 0, 1, 1);")
expect_error("[K, S, e] = dlqr(1, 1, 1, -1);")
expect_error("[K, L, Ac, Bc, Cc] = lqg(0, 1, 0, 1, 1, 1, 1);")
print("phase 314 lqg/dlqr: all tests passed")
