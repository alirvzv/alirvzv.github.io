#!/usr/bin/env python3
"""Phase 304 tests: cpsd, mscohere."""
import numpy as np
from scipy import signal

from mr import run_source, EvalError


def val(src, var="x"):
    return run_source(src).env[var]


def expect_error(src):
    try:
        run_source(src)
    except EvalError:
        return
    raise AssertionError(f"expected EvalError: {src}")

rng = np.random.default_rng(7)
x = rng.standard_normal(1024)
y = 2.0 * x
x_lit = "[" + " ".join(f"{v:.17g}" for v in x) + "]"
# cpsd(x, 2x) = 2 * Pxx (real), coherence identically 1.
f_ref, pxx_ref = signal.csd(x, x, fs=100.0, window="hann",
                            nperseg=128, noverlap=64, nfft=256)
src = (f"[pxy, f] = cpsd({x_lit}, 2*{x_lit}, 128, 64, 256, "
       "100); x = pxy;")
pxy = val(src).ravel()
assert np.allclose(pxy, 2 * pxx_ref, rtol=1e-10, atol=1e-14)
src = (f"[cxy, f] = mscohere({x_lit}, 2*{x_lit}, 128, 64, "
       "256, 100); x = cxy;")
assert np.allclose(val(src).ravel(), 1.0, atol=1e-12)
# Frequency grid ends at fs/2.
src = (f"[pxy, f] = cpsd({x_lit}, {x_lit}, 128, 64, 256, "
       "100); x = f(end);")
assert abs(float(val(src)[0, 0]) - 50.0) < 1e-12
# Independent noise: mean coherence near 1/nsegments, far
# below 1. Segments: (1024-128)/64+1 = 15 -> E[coh] ~ 1/15.
y2 = rng.standard_normal(1024)
y2_lit = "[" + " ".join(f"{v:.17g}" for v in y2) + "]"
src = (f"[cxy, f] = mscohere({x_lit}, {y2_lit}, 128, 64, "
       "256, 100); x = mean(cxy);")
mean_coh = float(val(src)[0, 0])
assert 0.02 < mean_coh < 0.25
# Delayed copy: cpsd phase slope = -delay samples at the peak
# bin of a pure tone. Tone at bin 10 of 256, delay 4 samples:
# phase = -2*pi*10*4/256.
t = np.arange(1024)
tone = np.sin(2 * np.pi * 10 * t / 256)
tone_d = np.sin(2 * np.pi * 10 * (t - 4) / 256)
tone_lit = "[" + " ".join(f"{v:.17g}" for v in tone) + "]"
toned_lit = "[" + " ".join(f"{v:.17g}" for v in tone_d) + "]"
src = (f"[pxy, f] = cpsd({tone_lit}, {toned_lit}, 256, 128, "
       "256, 256); x = pxy(11);")
phase = np.angle(val(src)[0, 0])
assert abs(phase - (-2 * np.pi * 10 * 4 / 256)) < 0.05

expect_error("[pxy, f] = cpsd([1 2 3 4], [1 2 3]);")
expect_error("[cxy, f] = mscohere(ones(1, 64), ones(1, 64), "
             "32, 32);")
expect_error("[pxy, f] = cpsd(ones(1, 64), ones(1, 64), "
             "128);")
print("phase 304 cpsd/mscohere: all tests passed")
