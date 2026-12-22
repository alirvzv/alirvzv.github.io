#!/usr/bin/env python3
"""Phase 432 tests: hinfsyn. Closed-loop norm checked on a freq grid."""
import numpy as np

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


# Plant xdot=-x+d+u, z=[x;u], y=x+n.  State feedback alone gives
# ||T|| < 1 easily; output feedback optimum is below 1 as well.
src = ("[K, gamma, info] = hinfsyn(-1, [1 0], 1, [1; 0], 1, "
       "[0; 1], [0 1]); ")
gamma = num(src + "x = gamma;")
assert 0.5 < gamma < 1.0
AK = np.asarray(val(src + "x = K.A;", "x"), dtype=float)
BK = np.asarray(val(src + "x = K.B;", "x"), dtype=float)
CK = np.asarray(val(src + "x = K.C;", "x"), dtype=float)
DK = np.asarray(val(src + "x = K.D;", "x"), dtype=float)
assert AK.shape == (1, 1) and DK[0, 0] == 0.0
# Closed loop w=[d;n] -> z=[x;u], norm on a dense grid <= gamma.
Acl = np.block([[np.array([[-1.0]]), CK], [BK, AK]])
Bcl = np.vstack([np.array([[1.0, 0.0]]),
                 BK @ np.array([[0.0, 1.0]])])
Ccl = np.array([[1.0, 0.0], [0.0, CK[0, 0]]])
assert np.max(np.linalg.eigvals(Acl).real) < 0
mx = 0.0
for w in np.logspace(-4, 4, 4000):
    G = Ccl @ np.linalg.solve(1j * w * np.eye(2) - Acl, Bcl)
    mx = max(mx, np.linalg.svd(G, compute_uv=False)[0])
assert mx <= gamma * 1.001, (mx, gamma)
assert mx > 0.8 * gamma            # bisection is near-optimal
assert num(src + "x = info.rhoXY;") < gamma ** 2
assert num(src + "x = info.maxPoleReal;") < 0

# Second-order plant, mixed-sensitivity-like weights.
src2 = ("[K, gamma, info] = hinfsyn([0 1; -2 -3], [0 0; 1 0], "
        "[0; 1], [1 0; 0 0; 0 0], [1 0], [0; 0; 1], [0 1]); ")
g2 = num(src2 + "x = gamma;")
assert 0 < g2 < 5
AK2 = np.asarray(val(src2 + "x = K.A;", "x"), dtype=float)
BK2 = np.asarray(val(src2 + "x = K.B;", "x"), dtype=float)
CK2 = np.asarray(val(src2 + "x = K.C;", "x"), dtype=float)
A = np.array([[0.0, 1.0], [-2.0, -3.0]])
B1 = np.array([[0.0, 0.0], [1.0, 0.0]])
B2 = np.array([[0.0], [1.0]])
C1 = np.array([[1.0, 0.0], [0.0, 0.0], [0.0, 0.0]])
C2 = np.array([[1.0, 0.0]])
D12 = np.array([[0.0], [0.0], [1.0]])
D21 = np.array([[0.0, 1.0]])
Acl = np.block([[A, B2 @ CK2], [BK2 @ C2, AK2]])
Bcl = np.vstack([B1, BK2 @ D21])
Ccl = np.block([[C1, D12 @ CK2]])
assert np.max(np.linalg.eigvals(Acl).real) < 0
mx = 0.0
for w in np.logspace(-4, 4, 4000):
    G = Ccl @ np.linalg.solve(1j * w * np.eye(4) - Acl, Bcl)
    mx = max(mx, np.linalg.svd(G, compute_uv=False)[0])
assert mx <= g2 * 1.001, (mx, g2)

expect_error("[K,g] = hinfsyn(-1, [1 0], 1, [1;0], 1, [0;0], [0 1]);")
expect_error("[K,g] = hinfsyn(-1, [1 0], 1, [1;0], 1, [0;1], [0 0]);")
expect_error("[K,g] = hinfsyn([1 2;3 4], [1 0], 1, [1;0], 1, [0;1], [0 1]);")
print("phase 432 hinfsyn: all tests passed")
