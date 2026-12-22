#!/usr/bin/env python3
"""Phase 435 tests: slidingmode. Reaching law checked by hand."""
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


# Double integrator, s = x1 + x2, x0 = [1;0] so s(0) = 1.
# Outside the layer sdot = -eta = -2: s reaches phi=0.05 at
# t = (1-0.05)/2 = 0.475, then decays exponentially inside.
src = ("[t, x, u, s] = slidingmode([0 1; 0 0], [0; 1], [1; 1], "
       "[1; 0], 2, 0.05, 6); ")
t = np.asarray(val(src + "y = t;", "y"), dtype=float).ravel()
x = np.asarray(val(src + "y = x;", "y"), dtype=float)
u = np.asarray(val(src + "y = u;", "y"), dtype=float).ravel()
s = np.asarray(val(src + "y = s;", "y"), dtype=float).ravel()
assert abs(s[0] - 1.0) < 1e-12
k = np.searchsorted(t, 0.25)
assert abs(s[k] - 0.5) < 0.01                 # s = 1 - 2t while reaching
k = np.searchsorted(t, 0.475)
assert abs(s[k] - 0.05) < 0.01
assert np.max(np.abs(s[t > 1.0])) < 0.05      # stays in boundary layer
# On the surface x2 = -x1, so x1 decays like e^{-t}: by t=6 tiny.
assert np.linalg.norm(x[-1]) < 0.01
assert np.all(np.isfinite(u))

# Matched constant disturbance dist=0.5, c'B=1: eta=2 > 0.5 keeps
# sliding; steady s = phi*dist/eta... sdot=-eta*s/phi+dist=0 ->
# s_ss = phi*dist/eta = 0.05*0.5/2 = 0.0125, state still regulated.
src = ("[t, x, u, s] = slidingmode([0 1; 0 0], [0; 1], [1; 1], "
       "[1; 0], 2, 0.05, 8, 0.5); ")
s = np.asarray(val(src + "y = s;", "y"), dtype=float).ravel()
x = np.asarray(val(src + "y = x;", "y"), dtype=float)
assert abs(s[-1] - 0.0125) < 0.005
assert np.linalg.norm(x[-1]) < 0.05

# Wider boundary layer -> less control activity (total variation).
def tv(phi):
    src = (f"[t, x, u, s] = slidingmode([0 1; 0 0], [0; 1], [1; 1], "
           f"[1; 0], 5, {phi}, 3); ")
    uu = np.asarray(val(src + "y = u;", "y"), dtype=float).ravel()
    return np.sum(np.abs(np.diff(uu)))
assert tv(0.5) < tv(0.01)

expect_error("[t,x,u,s] = slidingmode([0 1;0 0], [0;1], [1;0], [1;0], 2, 0.05, 6);")
expect_error("[t,x,u,s] = slidingmode([0 1;0 0], [0;1], [1;1], [1;0], -2, 0.05, 6);")
expect_error("[t,x,u,s] = slidingmode([0 1;0 0], [0 1], [1;1], [1;0], 2, 0.05, 6);")
print("phase 435 slidingmode: all tests passed")
