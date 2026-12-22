#!/usr/bin/env python3
"""Phase 315 tests: pzmap, ctrb, obsv, gram, isstable."""
import numpy as np

from mr import run_source, EvalError


def val(src, var="x"):
    return run_source(src).env[var]


def expect_error(src):
    try:
        run_source(src)
    except EvalError:
        return
    raise AssertionError(f"expected EvalError: {src}")

# pzmap (s+2)/((s+1)(s+2)) written unreduced: p={-1,-2}, z={-2}.
p = val("[p, z] = pzmap(tf([1 2], [1 3 2])); x = p;").ravel()
z = val("[p, z] = pzmap(tf([1 2], [1 3 2])); x = z;").ravel()
assert np.allclose(sorted(p.real), [-2, -1])
assert np.allclose(z, [-2])
# No zeros: empty.
z = val("[p, z] = pzmap(tf(1, [1 1])); x = z;")
assert z.size == 0

# ctrb/obsv hand: A=[0 1;-2 -3], B=[0;1]: [B AB] = [[0,1],
# [1,-3]]; C=[1 0]: [C; CA] = [[1,0],[0,1]].
co = val("x = ctrb([0 1; -2 -3], [0; 1]);")
assert np.allclose(co, [[0, 1], [1, -3]])
ob = val("x = obsv([0 1; -2 -3], [1 0]);")
assert np.allclose(ob, [[1, 0], [0, 1]])
# Rank-deficient pair: A=diag(-1,-2), B=[1;0] not controllable.
co = val("x = ctrb([-1 0; 0 -2], [1; 0]);")
assert np.linalg.matrix_rank(co) == 1

# gram scalar A=-1,B=1: -2W+1=0 -> W=0.5. Observability same.
assert abs(float(val("x = gram(-1, 1);")[0, 0]) - 0.5) < 1e-12
assert abs(float(val("x = gram(-1, 1, 'o');")[0, 0])
           - 0.5) < 1e-12
# 2-state gramian satisfies Lyapunov equation, PSD.
W = val("x = gram([0 1; -2 -3], [0; 1]);")
Am = np.array([[0.0, 1], [-2, -3]])
Bm = np.array([[0.0], [1]])
assert np.max(np.abs(Am @ W + W @ Am.T + Bm @ Bm.T)) < 1e-12
assert np.all(np.linalg.eigvalsh(W) > 0)
# Energy check: x0' W^-1 x0 is min control energy; W from
# integral of e^{At} B B' e^{A't} -- numeric quadrature.
from scipy.linalg import expm
ts = np.linspace(0, 30, 30001)
acc = np.zeros((2, 2))
for t in ts[::10]:
    v = expm(Am * t) @ Bm
    acc += v @ v.T
dt = ts[10] - ts[0]
acc *= dt
# trapezoid endpoint correction (left rule bias dt/2 * f(0))
acc -= dt / 2 * (Bm @ Bm.T)
assert np.max(np.abs(acc - W)) < 1e-4

# isstable: continuous, discrete (Ts>0), matrix, integrator.
assert bool(val("x = isstable(tf(1, [1 1]));")[0, 0]) is True
assert bool(val("x = isstable(tf(1, [1 -1]));")[0, 0]) is False
assert bool(val("x = isstable(tf(1, [1 0]));")[0, 0]) is False
assert bool(val("x = isstable([-1 0; 0 -2]);")[0, 0]) is True
src = "sysd = c2d(tf(1, [1 1]), 0.1); x = isstable(sysd);"
assert bool(val(src)[0, 0]) is True

expect_error("x = gram(1, 1);")
expect_error("x = ctrb([0 1; -2 -3], [1 0]);")
expect_error("[p, z] = pzmap(tf(1, 0));")
print("phase 315 pzmap/ctrb/obsv/gram/isstable: "
      "all tests passed")
