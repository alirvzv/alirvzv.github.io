#!/usr/bin/env python3
"""Phase 219 tests: spectrogram2 and pwelch2."""
import numpy as np

from mr import run_source, EvalError


def expect_error(src):
    try:
        run_source(src)
    except EvalError:
        return
    raise AssertionError(f"expected EvalError: {src}")


# Constant signal, rectangular window: all power at DC.
# Pxx(0) = 64 (density scaling), integral over f = 1 = mean square.
it = run_source("[Pxx, F] = pwelch2(ones(64, 1), ones(64, 1), "
                "0, 64, 1);")
pxx, f = it.env["Pxx"].ravel(), it.env["F"].ravel()
assert abs(pxx[0] - 64) < 1e-9
assert np.allclose(pxx[1:], 0, atol=1e-12)
assert abs(np.sum(pxx) * (f[1] - f[0]) - 1) < 1e-9

# Pure sine at 0.1 cycles/sample: peak at 0.1, total power 1/2.
it = run_source("[Pxx, F] = pwelch2(sin(2*pi*0.1*(0:1023)'), "
                "256, 128, 512, 1);")
pxx, f = it.env["Pxx"].ravel(), it.env["F"].ravel()
assert abs(f[np.argmax(pxx)] - 0.1) < 0.01
assert abs(np.trapz(pxx, f) - 0.5) < 0.01

# fs scales the frequency axis: same sine at fs=100 peaks at 10 Hz.
it = run_source("[Pxx, F] = pwelch2(sin(2*pi*0.1*(0:1023)'), "
                "256, 128, 512, 100);")
pxx, f = it.env["Pxx"].ravel(), it.env["F"].ravel()
assert abs(f[np.argmax(pxx)] - 10) < 1
assert abs(np.trapz(pxx, f) - 0.5) < 0.01

# Spectrogram shape: nfft=128 -> 65 freqs; 256 samples, window 64,
# hop 32 -> 7 segments centred at 32, 64, ..., 224.
it = run_source("[S, F, T, P] = spectrogram2("
                "sin(2*pi*0.1*(0:255)'), 64, 32, 128, 1);")
assert it.env["S"].shape == (65, 7)
assert np.allclose(it.env["T"].ravel(),
                   [32, 64, 96, 128, 160, 192, 224])
assert np.allclose(it.env["P"], np.abs(it.env["S"]) ** 2)
peak_row = np.argmax(it.env["P"][:, 3])
assert abs(it.env["F"][peak_row, 0] - 0.1) < 0.01

# Frequency step: first half 0.05, second half 0.25 cycles/sample;
# the spectrogram peak must move up between early and late segments.
it = run_source("x = [sin(2*pi*0.05*(0:255)'); "
                "sin(2*pi*0.25*(0:255)')]; "
                "[S, F, T, P] = spectrogram2(x, 64, 32, 256, 1);")
early = it.env["F"][np.argmax(it.env["P"][:, 1]), 0]
late = it.env["F"][np.argmax(it.env["P"][:, -2]), 0]
assert abs(early - 0.05) < 0.02
assert abs(late - 0.25) < 0.02

# Defaults run and give a one-sided spectrum.
it = run_source("[Pxx, F] = pwelch2(sin(2*pi*0.1*(0:255)'));")
assert it.env["Pxx"].shape == it.env["F"].shape
assert it.env["F"][0, 0] == 0 and it.env["F"][-1, 0] <= 0.5

expect_error("[Pxx, F] = pwelch2([1; 2; 3], 64);")       # window > x
expect_error("[Pxx, F] = pwelch2(ones(64,1), 32, 32);")  # noverlap
expect_error("[S, F] = spectrogram2(ones(64,1), 32, 16, 16);")
expect_error("[Pxx, F] = pwelch2(ones(64,1), 32, 16, 64, -1);")

print("phase 219: all tests passed")
