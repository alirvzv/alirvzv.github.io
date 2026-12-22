#!/usr/bin/env python3
"""Phase 745 tests: hilbert2. Analytic-signal references."""
import numpy as np

from mr import run_source, EvalError


def expect_error(src):
    try:
        run_source(src)
    except EvalError:
        return
    raise AssertionError(f"expected EvalError: {src}")


t = np.arange(256) / 256
x = np.cos(2 * np.pi * 16 * t)
r = run_source("t = (0:255)/256; x = cos(2*pi*16*t);"
               "[z, amp, phase, instFreq, info] = hilbert2(x, 256);")
# Real part reproduces x exactly; envelope of a pure tone is 1.
assert np.allclose(np.real(r.env["z"].ravel()), x, atol=1e-12)
assert np.allclose(r.env["amp"].ravel(), 1.0, atol=1e-10)
assert np.allclose(r.env["instFreq"].ravel()[1:], 16.0, atol=1e-8)
info = r.env["info"].data[0][0]
assert abs(float(info["meanFreq"][0, 0]) - 16.0) < 1e-8
assert float(info["bandwidth"][0, 0]) < 1e-8
# Amplitude modulation: envelope tracks 1 + 0.5 cos(2 pi 2 t).
r = run_source("t = (0:255)/256; x = (1 + 0.5*cos(2*pi*2*t)) .* cos(2*pi*32*t);"
               "[z, amp, phase, instFreq, info] = hilbert2(x, 256);")
env_true = 1 + 0.5 * np.cos(2 * np.pi * 2 * t)
assert np.max(np.abs(r.env["amp"].ravel() - env_true)) < 0.02
assert abs(float(r.env["info"].data[0][0]["meanFreq"][0, 0]) - 32.0) < 0.5
# Odd length: real part still exact.
r = run_source("t = (0:254)/255; x = cos(2*pi*10*t);"
               "[z, amp, phase, instFreq, info] = hilbert2(x, 255);")
x_odd = np.cos(2 * np.pi * 10 * np.arange(255) / 255)
assert np.allclose(np.real(r.env["z"].ravel()), x_odd, atol=1e-12)
expect_error("[z, a, p, f, info] = hilbert2(ones(1, 64), 0);")
expect_error("[z, a, p, f, info] = hilbert2([1 2], 100);")
print("phase 745 hilbert2: all tests passed")
