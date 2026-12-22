#!/usr/bin/env python3
"""Phase 301 tests: buttord, sosfilt. Hand/scipy references."""
import math

import numpy as np
from scipy import signal

from mr import run_source, EvalError


def val(src, var="x"):
    return run_source(src).env[var]


def num(src, var="x"):
    return float(val(src, var)[0, 0])


def expect_error(src):
    try:
        run_source(src)
    except EvalError:
        return
    raise AssertionError(f"expected EvalError: {src}")

# buttord digital: scipy reference and the warped-analog order
# formula n >= log10((10^(Rs/10)-1)/(10^(Rp/10)-1)) /
# (2*log10(tan(Ws*pi/2)/tan(Wp*pi/2))).
n_ref, wn_ref = signal.buttord(0.4, 0.6, 3, 40)
ratio = math.tan(0.6 * math.pi / 2) / math.tan(0.4 * math.pi / 2)
n_hand = math.ceil(math.log10((10 ** 4 - 1) / (10 ** 0.3 - 1))
                   / (2 * math.log10(ratio)))
assert n_ref == n_hand == 8
src = "[n, Wn] = buttord(0.4, 0.6, 3, 40); "
assert num(src + "x = n;") == 8
assert abs(num(src + "x = Wn;") - wn_ref) < 1e-12
# Designed filter meets spec: -3 dB at Wp, <= -40 dB at Ws.
b, a = signal.butter(8, wn_ref)
w, h = signal.freqz(b, a, worN=[0.4 * math.pi, 0.6 * math.pi])
assert abs(20 * math.log10(abs(h[0])) + 3) < 0.05
assert 20 * math.log10(abs(h[1])) <= -40
# Analog: order formula without warping, Wp=10 Ws=20.
n_a = math.ceil(math.log10((10 ** 4 - 1) / (10 ** 0.3 - 1))
                / (2 * math.log10(2)))
assert num("[n, Wn] = buttord(10, 20, 3, 40, 's'); x = n;") == n_a
# Highpass direction (Wp > Ws) works and stays minimal.
assert num("[n, Wn] = buttord(0.6, 0.4, 3, 40); x = n;") == 8
# Bandpass pair.
nb, wnb = signal.buttord([0.3, 0.6], [0.2, 0.7], 3, 40)
got = val("[n, Wn] = buttord([0.3 0.6], [0.2 0.7], 3, 40); "
          "x = [n Wn];")
assert np.allclose(got, [[nb, wnb[0], wnb[1]]], atol=1e-12)

# sosfilt: single pole section y[n] = x[n] + 0.5 y[n-1].
y = val("x = sosfilt([1 0 0 1 -0.5 0], [1 0 0 0]);")
assert np.allclose(y, [[1, 0.5, 0.25, 0.125]])
# Identity section, column orientation preserved.
y = val("x = sosfilt([2 0 0 1 0 0], [1; 2; 3]);")
assert np.allclose(y, [[2], [4], [6]])
# Two sections vs scipy reference on a fixed signal.
sos = np.array([[0.2, 0.4, 0.2, 1, -0.5, 0.1],
                [1, -1, 0.5, 1, 0.2, -0.1]])
sig = np.sin(np.arange(20))
src = ("sos = [0.2 0.4 0.2 1 -0.5 0.1; 1 -1 0.5 1 0.2 -0.1]; "
       "x = sosfilt(sos, sin(0:19));")
assert np.allclose(val(src).ravel(), signal.sosfilt(sos, sig),
                   atol=1e-12)
# Matrix input filters down columns by default.
y = val("x = sosfilt([1 0 0 1 -0.5 0], [1 2; 0 0; 0 0]);")
assert np.allclose(y, [[1, 2], [0.5, 1], [0.25, 0.5]])

expect_error("[n, Wn] = buttord(0.4, 0.6, 40, 3);")
expect_error("[n, Wn] = buttord(0.4, 1.2, 3, 40);")
expect_error("[n, Wn] = buttord(0.4, 0.4, 3, 40);")
expect_error("y = sosfilt([1 0 0 0 0 0], [1 2]);")
expect_error("y = sosfilt([1 0 0 1 0], [1 2]);")
print("phase 301 buttord/sosfilt: all tests passed")
