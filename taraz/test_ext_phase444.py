#!/usr/bin/env python3
"""Phase 444 tests: faulttolerant. Fault estimate must converge."""
import numpy as np

from mr import run_source, EvalError


def val(src, var):
    return run_source(src).env[var]


def num(src):
    return float(np.asarray(val(src, "q"), dtype=float)[0, 0])


def expect_error(src):
    try:
        run_source(src)
    except EvalError:
        return
    raise AssertionError(f"expected EvalError: {src}")


# Double integrator, K=[1 1.4], actuator bias fault 0.8 at t=2.
# Without accommodation the steady state would sit at x1 = f/K1 =
# 0.8; with fhat subtracted it must return to the origin and
# fhat -> 0.8 exactly (augmented observer, constant fault).
src = ("[t, x, u, res, info] = faulttolerant([0 1; 0 0], [0; 1], "
       "[1 0], [1 1.4], [1; 0], 0.8, 2, 12); ")
t = np.asarray(val(src + "q = t;", "q"), dtype=float).ravel()
x = np.asarray(val(src + "q = x;", "q"), dtype=float)
u = np.asarray(val(src + "q = u;", "q"), dtype=float).ravel()
res = np.asarray(val(src + "q = res;", "q"), dtype=float).ravel()
assert abs(num(src + "q = info.faultHat;") - 0.8) < 0.01
assert np.linalg.norm(x[-1]) < 0.01
assert abs(u[-1] + 0.8) < 0.02          # u_ss cancels the fault
detect = num(src + "q = info.detectTime;")
assert 2.0 <= detect < 3.0
# Residual small before the fault (observer converged) and at end,
# with a clear spike in between.
assert np.max(np.abs(res[t < 2.0])) < 1e-9
assert np.max(np.abs(res[t > 10])) < 0.01
assert num(src + "q = info.peakResidual;") > 0.02

# No fault: estimate stays at 0, plain regulation.
src = ("[t, x, u, res, info] = faulttolerant([0 1; 0 0], [0; 1], "
       "[1 0], [1 1.4], [1; 0], 0, 2, 8); ")
assert abs(num(src + "q = info.faultHat;")) < 0.01
x = np.asarray(val(src + "q = x;", "q"), dtype=float)
assert np.linalg.norm(x[-1]) < 0.01

# Negative fault on a stable plant.
src = ("[t, x, u, res, info] = faulttolerant([-1 0; 0 -2], [1; 1], "
       "[1 1], [2 1], [1; 1], -1.5, 1, 10); ")
assert abs(num(src + "q = info.faultHat;") + 1.5) < 0.05
assert num(src + "q = info.finalNorm;") < 0.05

expect_error("[t,x,u,r,i] = faulttolerant([0 1;0 0], [0;1], [1 0], [-1 -1], [1;0], 0.8, 2, 12);")
expect_error("[t,x,u,r,i] = faulttolerant([0 1;0 0], [0;1], [1 0], [1 1.4], [1;0], 0.8, 20, 12);")
print("phase 444 faulttolerant: all tests passed")
