#!/usr/bin/env python3
"""Phase 439 tests: neuralcontrol on a known nonlinear plant."""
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


# Plant y(k+1) = 0.6 y(k)/(1+y(k)^2) + 0.8 u(k)^3, excited by a
# deterministic multi-sine.  Model must identify it (small rmse
# against the output scale ~0.8) and track ref = 0.5: the exact
# steady input solves 0.8 u^3 = 0.5 - 0.6*0.5/1.25 = 0.26,
# u = (0.325)^(1/3) = 0.687.
gen = ("N = 300; u = zeros(N,1); y = zeros(N,1); "
       "for k = 1:N-1 "
       "u(k) = 0.7*sin(0.11*k) + 0.3*sin(0.031*k + 1); "
       "y(k+1) = 0.6*y(k)/(1+y(k)^2) + 0.8*u(k)^3; end; "
       "u(N) = u(N-1); ")
src = gen + ("[yhat, uSim, info] = neuralcontrol(u, y, 1, 1, 10, "
             "1500, 0.5*ones(30,1)); ")
rmse = float(np.asarray(val(src + "q = info.rmse;", "q"),
                        dtype=float)[0, 0])
ysim = np.asarray(val(src + "q = info.ySim;", "q"),
                  dtype=float).ravel()
usim = np.asarray(val(src + "q = uSim;", "q"), dtype=float).ravel()
yhat = np.asarray(val(src + "q = yhat;", "q"), dtype=float).ravel()
assert rmse < 0.02, rmse
assert len(yhat) == 299 and len(usim) == 30
assert abs(ysim[-1] - 0.5) < 0.02
assert abs(usim[-1] - 0.325 ** (1 / 3)) < 0.05
assert np.max(np.abs(ysim[5:] - 0.5)) < 0.05

# Linear plant y(k+1) = 0.5 y(k) + u(k): identification near-exact,
# tracking ref = 1 needs u_ss = 0.5.
gen2 = ("N = 200; u = sin(0.3*(1:N))'; y = zeros(N,1); "
        "for k = 1:N-1 y(k+1) = 0.5*y(k) + u(k); end; ")
src = gen2 + ("[yhat, uSim, info] = neuralcontrol(u, y, 1, 1, 6, "
              "1000, ones(20,1)); ")
rmse = float(np.asarray(val(src + "q = info.rmse;", "q"),
                        dtype=float)[0, 0])
usim = np.asarray(val(src + "q = uSim;", "q"), dtype=float).ravel()
assert rmse < 0.01, rmse
assert abs(usim[-1] - 0.5) < 0.03

expect_error("[a,b,c] = neuralcontrol(ones(30,1), ones(29,1), 1, 1, 4, 10, 1);")
expect_error("[a,b,c] = neuralcontrol(ones(30,1), ones(30,1), 0, 1, 4, 10, 1);")
expect_error("[a,b,c] = neuralcontrol(ones(10,1), ones(10,1), 1, 1, 4, 10, 1);")
print("phase 439 neuralcontrol: all tests passed")
