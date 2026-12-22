#!/usr/bin/env python3
"""Phase 710 tests: audioclass. Hand-computed spectral features."""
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

# Pure 1000 Hz tone at fs=8000: centroid and dominant frequency are
# 1000 Hz, zero-crossing rate is 2*1000/8000 = 0.25 per sample.
src = ("fs = 8000; t = (0:7999)/fs; "
       "[label, scores, info] = audioclass(sin(2*pi*1000*t), fs); ")
assert val(src + "x = label;", "x") == "tone"
assert abs(num(src + "x = info.centroidHz;") - 1000) < 5
assert abs(num(src + "x = info.dominantHz;") - 1000) < 2
assert abs(num(src + "x = info.zeroCrossingRate;") - 0.25) < 0.01
assert abs(num(src + "x = sum(scores);") - 1) < 1e-12
assert num(src + "x = scores(2);") > 0.9
# Deterministic hash noise: flat spectrum, labelled noise.
src2 = ("fs = 8000; x = mod(sin(12.9898*(1:8000))*43758.5453, 1)"
        "-0.5; [label, scores, info] = audioclass(x, fs); ")
assert val(src2 + "x = label;", "x") == "noise"
assert num(src2 + "x = info.flatness;") > 0.3
# Silence is silence, with all score on the first class.
src3 = "[label, scores] = audioclass(zeros(1,1000), 8000); "
assert val(src3 + "x = label;", "x") == "silence"
assert num(src3 + "x = scores(1);") == 1
expect_error("audioclass(sin(1:100), -8000);")
expect_error("audioclass(sin(1:8), 8000);")
print("phase 710 audioclass: all tests passed")
