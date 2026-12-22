#!/usr/bin/env python3
"""Phase 180 tests: tf / bode / nyquist / margin (hand-computed)."""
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


sys_ = val("sys = tf(1, [1 2 1]);", "sys").data[0][0]
assert np.allclose(sys_["Numerator"], [[1]])
assert np.allclose(sys_["Denominator"], [[1, 2, 1]])
assert sys_["Ts"][0, 0] == 0
# bode 1/(s+1) at w=1: mag 1/sqrt2, phase -45
src = "[mag, phase, w] = bode(tf(1, [1 1]), [0 1 10]);"
mag = val(src, "mag")
phase = val(src, "phase")
assert abs(mag[0, 0] - 1) < 1e-12, mag
assert abs(mag[1, 0] - 1 / np.sqrt(2)) < 1e-12, mag
assert abs(phase[1, 0] + 45) < 1e-9, phase
# nyquist at w=0 -> 1+0i; w=1 -> 0.5-0.5i
src2 = "[re, im, w] = nyquist(tf(1, [1 1]), [0 1]);"
assert np.allclose(val(src2, "re").ravel(), [1, 0.5])
assert np.allclose(val(src2, "im").ravel(), [0, -0.5])
# margin 1/(s(s+1)): gain crossover w=0.7862, Pm=51.83, Gm=Inf
src3 = "[Gm, Pm, Wcg, Wcp] = margin(tf(1, [1 1 0]));"
assert np.isinf(val(src3, "Gm")[0, 0]), val(src3, "Gm")
assert abs(val(src3, "Pm")[0, 0] - 51.83) < 0.1, val(src3, "Pm")
assert abs(val(src3, "Wcp")[0, 0] - 0.7862) < 0.001
# margin 1/(s+1)^3: phase -180 at w=sqrt(3), |G|=1/8 -> Gm=8
src4 = "[Gm, Pm, Wcg, Wcp] = margin(tf(1, [1 3 3 1]));"
assert abs(val(src4, "Gm")[0, 0] - 8) < 0.01, val(src4, "Gm")
assert abs(val(src4, "Wcg")[0, 0] - np.sqrt(3)) < 0.001
# errors
expect_error("sys = tf([1 2 3], [1 1]);")          # improper
expect_error("sys = tf(1, [0 0]);")                 # zero denominator
expect_error("[mag, phase, w] = bode(tf(1, [1 1]), [-1 1]);")
print("phase180 ok")
