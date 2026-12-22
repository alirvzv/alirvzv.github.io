#!/usr/bin/env python3
"""Phase 442 tests: smithpredictor vs plain PI, same gains."""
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


# Dead-time-dominant plant K=1, tau=2, theta=3; PI tuned for the
# delay-free plant (Kp=2, Ti=2 cancels the plant pole: loop
# 2/(2s) -> closed loop 1/(s+1) before the delay).  Smith loop:
# y = e^{-3s}/(s+1), no overshoot, y(3+1)=1-exp(-1)=0.632.
src = "[t, y, u, info] = smithpredictor(1, 2, 3, 2, 2, 40); "
t = np.asarray(val(src + "q = t;", "q"), dtype=float).ravel()
y = np.asarray(val(src + "q = y;", "q"), dtype=float).ravel()
assert np.max(np.abs(y[t < 2.99])) < 1e-9     # dead time respected
k = np.searchsorted(t, 4.0)
assert abs(y[k] - (1 - np.exp(-1))) < 0.02
assert num(src + "q = info.peak;") < 1.02     # essentially no overshoot
assert abs(y[-1] - 1.0) < 1e-3
# Plain PI with the same aggressive gains oscillates badly:
# much larger peak and IAE.
assert num(src + "q = info.peakPlain;") > 1.3
assert num(src + "q = info.iaePlain;") > 2 * num(src + "q = info.iae;")

# No dead time: Smith and plain coincide.
src = "[t, y, u, info] = smithpredictor(1, 2, 0, 2, 2, 20); "
assert abs(num(src + "q = info.peak;") -
           num(src + "q = info.peakPlain;")) < 1e-3
y = np.asarray(val(src + "q = y;", "q"), dtype=float).ravel()
t = np.asarray(val(src + "q = t;", "q"), dtype=float).ravel()
k = np.searchsorted(t, 1.0)
assert abs(y[k] - (1 - np.exp(-1))) < 0.02    # 1/(s+1) step

expect_error("[t,y,u,i] = smithpredictor(0, 2, 3, 2, 2, 40);")
expect_error("[t,y,u,i] = smithpredictor(1, 2, -3, 2, 2, 40);")
expect_error("[t,y,u,i] = smithpredictor(1, 2, 3, 2, 0, 40);")
print("phase 442 smithpredictor: all tests passed")
