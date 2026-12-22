#!/usr/bin/env python3
"""Phase 742 tests: synchrosqueeze. Tone/chirp ridge references."""
import numpy as np

from mr import run_source, EvalError


def expect_error(src):
    try:
        run_source(src)
    except EvalError:
        return
    raise AssertionError(f"expected EvalError: {src}")


# Pure 64 Hz tone: every frame's ridge sits on 64 Hz.
r = run_source("t = (0:1023)/1024; x = cos(2*pi*64*t);"
               "[S, freqs, info] = synchrosqueeze(x, 1024, 128);")
ridge = r.env["info"].data[0][0]["ridgeFreq"].ravel()
assert np.all(np.abs(ridge - 64.0) <= 8.0), ridge
# Linear chirp 20 -> 100 Hz over 1 s: ridge climbs monotonically-ish.
r = run_source("t = (0:1023)/1024; x = cos(2*pi*(20*t + 40*t.^2));"
               "[S, freqs, info] = synchrosqueeze(x, 1024, 128);")
info = r.env["info"].data[0][0]
ridge = info["ridgeFreq"].ravel()
assert ridge[0] < 40 and ridge[-1] > 80, ridge
assert np.corrcoef(ridge, np.arange(len(ridge)))[0, 1] > 0.98
# Squeezing sharpens: entropy below the plain STFT entropy.
assert float(info["entropy"][0, 0]) < float(info["entropyStft"][0, 0])
assert r.env["S"].shape[0] == len(r.env["freqs"])
expect_error("[S, f, info] = synchrosqueeze(ones(1, 128), 100, 8);")
expect_error("[S, f, info] = synchrosqueeze(ones(1, 128), 0);")
print("phase 742 synchrosqueeze: all tests passed")
