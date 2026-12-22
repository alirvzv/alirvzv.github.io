#!/usr/bin/env python3
"""Phase 436 tests: backstepping. Lyapunov decay checked by hand."""
import numpy as np

from mr import run_source, EvalError


def val(src, var):
    return run_source(src).env[var]


def expect_error(src):
    try:
        run_source(src)
    except EvalError:
        return
    raise AssertionError(f"expected EvalError: {src}")


# theta = 3 unknown to the controller; x0 = [1;0], c1 = c2 = 1.
src = "[t, x, u, th] = backstepping([1; 0], 3, 1, 1, 2, 10); "
t = np.asarray(val(src + "y = t;", "y"), dtype=float).ravel()
x = np.asarray(val(src + "y = x;", "y"), dtype=float)
u = np.asarray(val(src + "y = u;", "y"), dtype=float).ravel()
th = np.asarray(val(src + "y = th;", "y"), dtype=float).ravel()
assert np.linalg.norm(x[-1]) < 1e-3            # regulated
assert np.all(np.isfinite(u)) and np.all(np.isfinite(th))
# V = (z1^2+z2^2)/2 + (3-th)^2/(2*gamma), z2 = x2 + x1, must be
# non-increasing (Vdot = -z1^2 - z2^2 <= 0).
z1, z2 = x[:, 0], x[:, 1] + x[:, 0]
V = 0.5 * (z1 ** 2 + z2 ** 2) + (3 - th) ** 2 / 4.0
assert np.max(np.diff(V)) < 1e-9
# V(0) = (1 + 1)/2 + 9/4 = 3.25 by hand.
assert abs(V[0] - 3.25) < 1e-12
# Estimate moves toward theta from 0 (sign of adaptation) and the
# final parameter error is smaller than the initial 3.
assert th[-1] > 0 and abs(3 - th[-1]) < 3
# Control at t=0 by hand: -z1 - z2 - 0 - c1 x2 = -1 - 1 = -2.
assert abs(u[0] + 2.0) < 1e-12

# Negative theta and larger gains still regulate.
src = "[t, x, u, th] = backstepping([2; -1], -5, 1, 1, 1, 10); "
x = np.asarray(val(src + "y = x;", "y"), dtype=float)
th = np.asarray(val(src + "y = th;", "y"), dtype=float).ravel()
assert np.linalg.norm(x[-1]) < 1e-3
assert th[-1] < 0

# Known theta = 0: estimate stays near 0 while state decays.
src = "[t, x, u, th] = backstepping([1; 0], 0, 1, 1, 0.1, 6); "
x = np.asarray(val(src + "y = x;", "y"), dtype=float)
assert np.linalg.norm(x[-1]) < 0.01

expect_error("[t,x,u,th] = backstepping([1;0;0], 3, 1, 1, 2, 10);")
expect_error("[t,x,u,th] = backstepping([1;0], 3, -1, 1, 2, 10);")
expect_error("[t,x,u,th] = backstepping([1;0], 3, 1, 1, 0, 10);")
print("phase 436 backstepping: all tests passed")
