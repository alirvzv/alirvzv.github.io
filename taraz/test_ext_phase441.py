#!/usr/bin/env python3
"""Phase 441 tests: internalmodel. Analytic IMC response by hand."""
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


# Perfect model K=2, tau=5, theta=1, lambda=2: closed loop is
# e^{-s}/(2s+1), so y=0 for t<1 and y(1+2)=1-exp(-1)=0.632.
src = "[t, y, u, info] = internalmodel(2, 5, 1, 2, 30); "
t = np.asarray(val(src + "q = t;", "q"), dtype=float).ravel()
y = np.asarray(val(src + "q = y;", "q"), dtype=float).ravel()
u = np.asarray(val(src + "q = u;", "q"), dtype=float).ravel()
assert np.max(np.abs(y[t < 0.99])) < 1e-9
k = np.searchsorted(t, 3.0)
assert abs(y[k] - (1 - np.exp(-1))) < 0.01
k = np.searchsorted(t, 5.0)
assert abs(y[k] - (1 - np.exp(-2))) < 0.01
assert abs(y[-1] - 1.0) < 1e-3
assert abs(u[-1] - 0.5) < 0.01            # u_ss = 1/K
assert num(src + "q = info.overshoot;") < 0.01
# IMC-PID gains by hand: Kp=(5+0.5)/(2*(2+0.5))=1.1, Ti=5.5,
# Td=5*1/(10+1)=0.4545.
assert abs(num(src + "q = info.pidKp;") - 1.1) < 1e-12
assert abs(num(src + "q = info.pidTi;") - 5.5) < 1e-12
assert abs(num(src + "q = info.pidTd;") - 5 / 11) < 1e-12

# Plant mismatch (gain +50%, slower, more delay): still offset-free.
src = "[t, y, u, info] = internalmodel(2, 5, 1, 2, 60, 3, 7, 1.5); "
y = np.asarray(val(src + "q = y;", "q"), dtype=float).ravel()
assert abs(y[-1] - 1.0) < 0.01
assert np.max(y) < 1.5

# Smaller lambda -> faster rise (y at fixed t larger).
def yat(lam):
    src = f"[t, y, u, info] = internalmodel(2, 5, 1, {lam}, 30); "
    t = np.asarray(val(src + "q = t;", "q"), dtype=float).ravel()
    y = np.asarray(val(src + "q = y;", "q"), dtype=float).ravel()
    return y[np.searchsorted(t, 4.0)]
assert yat(1) > yat(4)

expect_error("[t,y,u,i] = internalmodel(0, 5, 1, 2, 30);")
expect_error("[t,y,u,i] = internalmodel(2, -5, 1, 2, 30);")
expect_error("[t,y,u,i] = internalmodel(2, 5, -1, 2, 30);")
print("phase 441 internalmodel: all tests passed")
