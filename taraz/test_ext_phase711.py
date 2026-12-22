#!/usr/bin/env python3
"""Phase 711 tests: noisereduce. Error must fall below the noise."""
from mr import run_source, EvalError


def val(src, var):
    return run_source(src).env[var]


def num(src, var="x"):
    return float(val(src, var)[0, 0])


def expect_error(src):
    try:
        run_source(src)
    except EvalError:
        return
    raise AssertionError(f"expected EvalError: {src}")

# Gated 500 Hz tone in constant hash noise: the percentile noise
# estimate sees noise-only frames in the gaps, and the residual
# error against the clean signal must drop below the noise RMS
# (0.5/sqrt(12) = 0.144 for uniform hash noise on [-0.25, 0.25]).
src = ("fs = 8000; t = (0:7999)/fs; "
       "gate = [zeros(1,2000), ones(1,4000), zeros(1,2000)]; "
       "clean = sin(2*pi*500*t) .* gate; "
       "noise = 0.5*(mod(sin(12.9898*(1:8000))*43758.5453,1)-0.5); "
       "x = clean + noise; [y, info] = noisereduce(x', fs); ")
assert num(src + "x = numel(y);") == 8000
err = num(src + "x = sqrt(mean((y - clean').^2));")
assert err < num(src + "x = sqrt(mean(noise.^2));")
assert num(src + "x = info.outputRms;") < num(src + "x = info.inputRms;")
# Noise-only head with NoiseFrames: same requirement.
src2 = ("fs = 8000; t = (0:7999)/fs; "
        "clean = [zeros(1,1000), sin(2*pi*500*t(1001:8000))]; "
        "noise = 0.5*(mod(sin(12.9898*(1:8000))*43758.5453,1)-0.5); "
        "x = clean + noise; "
        "[y, info] = noisereduce(x', fs, 'NoiseFrames', 6); ")
err2 = num(src2 + "x = sqrt(mean((y - clean').^2));")
assert err2 < num(src2 + "x = sqrt(mean(noise.^2));") / 2
expect_error("noisereduce(sin(1:1000), 8000, 'Alpha', 1.5);")
expect_error("noisereduce(sin(1:1000), 8000, 'FrameSize', 500);")
expect_error("noisereduce(sin(1:32), 8000);")
print("phase 711 noisereduce: all tests passed")
