#!/usr/bin/env python3
"""Phase 437 tests: adaptivecontrol (MRAC). Ideal gains by hand."""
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


# Plant a=1, b=2; model am=bm=3 (unit DC gain), r=1.
# Ideal gains: theta_r* = bm/b = 1.5, theta_y* = (a-am)/b = -1.
src = "[t, y, ym, u, theta] = adaptivecontrol(1, 2, 3, 3, 1, 20, 5); "
t = np.asarray(val(src + "q = t;", "q"), dtype=float).ravel()
y = np.asarray(val(src + "q = y;", "q"), dtype=float).ravel()
ym = np.asarray(val(src + "q = ym;", "q"), dtype=float).ravel()
u = np.asarray(val(src + "q = u;", "q"), dtype=float).ravel()
th = np.asarray(val(src + "q = theta;", "q"), dtype=float)
# Reference model analytic: ym = 1 - exp(-3t).
assert np.max(np.abs(ym - (1 - np.exp(-3 * t)))) < 1e-6
assert abs(y[-1] - 1.0) < 0.01
assert abs(y[-1] - ym[-1]) < 0.01
# Steady control by hand: u_ss = a*y_ss/b = 0.5.
assert abs(u[-1] - 0.5) < 0.02
# Gains move from 0 toward the ideal pair (exact convergence needs
# excitation; with constant r only the combination thr + thy*y_ss
# is pinned: thr*1 + thy*1 = 0.5).
assert abs(th[-1, 0] + th[-1, 1] - 0.5) < 0.02
assert th[-1, 0] > 0.5 and th[-1, 1] < 0
# Lyapunov V non-increasing.
e = y - ym
V = e ** 2 / 2 + 2.0 * ((th[:, 0] - 1.5) ** 2 +
                        (th[:, 1] + 1.0) ** 2) / (2 * 5)
assert np.max(np.diff(V)) < 1e-9

# Unstable plant a=-1 (pole at +1), b=1: MRAC still tracks.
src = "[t, y, ym, u, theta] = adaptivecontrol(-1, 1, 2, 2, 1, 20, 5); "
y = np.asarray(val(src + "q = y;", "q"), dtype=float).ravel()
ym = np.asarray(val(src + "q = ym;", "q"), dtype=float).ravel()
assert abs(y[-1] - 1.0) < 0.02
assert np.max(np.abs(y)) < 5

# Negative b: sign knowledge suffices.
src = "[t, y, ym, u, theta] = adaptivecontrol(1, -2, 3, 3, 1, 20, 5); "
y = np.asarray(val(src + "q = y;", "q"), dtype=float).ravel()
assert abs(y[-1] - 1.0) < 0.02

expect_error("[t,y,ym,u,th] = adaptivecontrol(1, 0, 3, 3, 1, 20, 5);")
expect_error("[t,y,ym,u,th] = adaptivecontrol(1, 2, -3, 3, 1, 20, 5);")
expect_error("[t,y,ym,u,th] = adaptivecontrol(1, 2, 3, 3, 1, 20, 0);")
print("phase 437 adaptivecontrol: all tests passed")
