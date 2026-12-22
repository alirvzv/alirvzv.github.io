#!/usr/bin/env python3
"""Phase 204 tests: audioread/audiowrite/audioinfo round trips."""
import os
import tempfile

import numpy as np

from mr import EvalError, run_source


def val(src, var):
    return run_source(src).env[var]


with tempfile.TemporaryDirectory() as tmp:
    wav = os.path.join(tmp, "tone.wav")
    # 16-bit: 0, 0.5, -0.5 are exact; 1 clips to 32767/32768.
    run_source(f"audiowrite('{wav}', [0; 0.5; -0.5; 1], 8000);")
    src = f"[y, fs] = audioread('{wav}');"
    assert np.allclose(val(src, "y").ravel(),
                       [0, 0.5, -0.5, 32767 / 32768], atol=1e-12)
    assert val(src, "fs")[0, 0] == 8000
    # Sample range is 1-based; Inf end reads to the last sample.
    y = val(f"y = audioread('{wav}', [2 Inf]);", "y")
    assert np.allclose(y.ravel(), [0.5, -0.5, 32767 / 32768], atol=1e-12)

    # Stereo 24-bit round trip within one LSB.
    wav24 = os.path.join(tmp, "stereo.wav")
    run_source(f"audiowrite('{wav24}', [0.25 -0.25; 0.1 0.2], 44100, "
               "'BitsPerSample', 24);")
    y = val(f"y = audioread('{wav24}');", "y")
    assert y.shape == (2, 2)
    assert np.allclose(y, [[0.25, -0.25], [0.1, 0.2]], atol=1e-6)

    # 8-bit: -1 -> 0/128-1 = -1 exactly, 0 -> 0.
    wav8 = os.path.join(tmp, "eight.wav")
    run_source(f"audiowrite('{wav8}', [-1; 0], 4000, 'BitsPerSample', 8);")
    y = val(f"y = audioread('{wav8}');", "y")
    assert np.allclose(y.ravel(), [-1, 0], atol=1e-12)

    info = val(f"info = audioinfo('{wav}');", "info").data[0][0]
    assert info["SampleRate"][0, 0] == 8000
    assert info["NumChannels"][0, 0] == 1
    assert info["BitsPerSample"][0, 0] == 16
    assert info["TotalSamples"][0, 0] == 4
    assert abs(info["Duration"][0, 0] - 4 / 8000) < 1e-12
    assert info["AudioFormat"] == "PCM"

    for bad in (f"audioread('{tmp}/missing.wav');",
                f"audioread('{wav}', [5 6]);",
                f"audiowrite('{wav}', [0; 0.5], 8000, 'BitsPerSample', 12);",
                f"audiowrite('{wav}', [0; nan], 8000);",
                f"audiowrite('{wav}', [0; 0.5], -8000);"):
        try:
            run_source(bad)
            raise AssertionError(f"expected EvalError: {bad}")
        except EvalError:
            pass

print("test_ext_phase204: all passed")
