#!/usr/bin/env python3
"""Phase 440 tests: repetitivecontrol. Error must collapse."""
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


# Plant y+ = 0.5 y + u, r = sin over 20 samples.  First period
# U = 0 so y = 0 and RMS = RMS(sin) = 1/sqrt(2).  Learning must
# drive the periodic error to near zero (plant is invertible).
src = ("r = sin(2*pi*(0:19)/20)'; [y, e, info] = "
       "repetitivecontrol(0.5, 1, 1, r, 30, 0.8, 0.99); ")
rms = np.asarray(val(src + "q = info.rmsPerPeriod;", "q"),
                 dtype=float).ravel()
y = np.asarray(val(src + "q = y;", "q"), dtype=float).ravel()
e = np.asarray(val(src + "q = e;", "q"), dtype=float).ravel()
assert abs(rms[0] - 1 / np.sqrt(2)) < 1e-12
assert rms[-1] < 0.01 * rms[0]
assert rms[-1] < rms[9] < rms[2]
assert len(y) == 600
# Last-period output tracks r sample by sample.
r = np.sin(2 * np.pi * np.arange(20) / 20)
assert np.max(np.abs(y[-20:] - r)) < 0.02
assert np.max(np.abs(e[-20:] - (r - y[-20:]))) < 1e-12

# Constant reference r = 1: exact steady input u = 0.5 (y=0.5y+u).
src = ("[y, e, info] = repetitivecontrol(0.5, 1, 1, ones(10,1), "
       "80, 0.8, 1); ")
U = np.asarray(val(src + "q = info.U;", "q"), dtype=float).ravel()
rms = np.asarray(val(src + "q = info.rmsPerPeriod;", "q"),
                 dtype=float).ravel()
assert rms[-1] < 1e-3
assert np.max(np.abs(U - 0.5)) < 0.01

# Second-order plant with periodic square-ish reference.
src = ("r = sign(sin(2*pi*(0:39)/40))'; [y, e, info] = "
       "repetitivecontrol([0 1; -0.5 1.2], [0; 1], [1 0], r, 60, "
       "0.25, 0.99, 2); ")
rms = np.asarray(val(src + "q = info.rmsPerPeriod;", "q"),
                 dtype=float).ravel()
assert rms[-1] < 0.2 * rms[0]

expect_error("[y,e,i] = repetitivecontrol(0.5, 1, 1, ones(10,1), 5, 0.8, 1.5);")
expect_error("[y,e,i] = repetitivecontrol(0.5, 1, 1, ones(10,1), 5, 0, 0.9);")
expect_error("[y,e,i] = repetitivecontrol([0 1;0 0], [0;1], [1 0 0], ones(10,1), 5, 0.8, 0.9);")
print("phase 440 repetitivecontrol: all tests passed")
