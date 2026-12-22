#!/usr/bin/env python3
"""Phase 739 tests: wavelet2. Tone/impulse localisation references."""
import numpy as np

from mr import run_source, EvalError


def expect_error(src):
    try:
        run_source(src)
    except EvalError:
        return
    raise AssertionError(f"expected EvalError: {src}")


# 16 Hz cosine at fs=256: peak frequency near 16, peak |W| near 1.
r = run_source("t = (0:255)/256; x = cos(2*pi*16*t);"
               "[W, freqs, info] = wavelet2(x, 2.^(1:0.1:6), 256);")
info = r.env["info"].data[0][0]
assert abs(float(info["peakFreq"][0, 0]) - 16.0) < 1.5
assert 0.9 < np.max(np.abs(r.env["W"])) < 1.1
# freqs = 6*fs/(2*pi*scale): check one row by hand.
scales = 2.0 ** np.arange(1, 6.01, 0.1)
assert np.allclose(r.env["freqs"].ravel(), 6 * 256 / (2 * np.pi * scales))
# Impulse at sample 100 (1-based): scalogram peaks there in time.
r = run_source("x = zeros(1, 256); x(100) = 1;"
               "[W, freqs, info] = wavelet2(x, 2.^(1:0.5:5), 256);")
assert abs(float(r.env["info"].data[0][0]["peakIndex"][0, 0]) - 100) <= 2
# Two tones: rows near each frequency carry the energy.
r = run_source("t = (0:511)/512; x = cos(2*pi*8*t) + cos(2*pi*64*t);"
               "[W, freqs, info] = wavelet2(x, 2.^(0.5:0.25:7), 512);")
row_energy = np.mean(np.abs(r.env["W"]) ** 2, axis=1)
f = r.env["freqs"].ravel()
assert row_energy[np.argmin(np.abs(f - 8))] > 5 * row_energy[np.argmin(np.abs(f - 24))]
assert row_energy[np.argmin(np.abs(f - 64))] > 5 * row_energy[np.argmin(np.abs(f - 24))]
expect_error("[W, f, info] = wavelet2(ones(1, 64), [1 -2], 100);")
expect_error("[W, f, info] = wavelet2(ones(1, 64), [1 2], 0);")
print("phase 739 wavelet2: all tests passed")
