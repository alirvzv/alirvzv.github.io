#!/usr/bin/env python3
"""Phase 713 tests: beamforming. Plane wave from a known angle."""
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

# 1000 Hz plane wave from +30 degrees on 4 microphones spaced
# 0.05 m: steering to 30 degrees aligns the channels, so the output
# keeps unit amplitude and the pattern peaks at 30 degrees.
src = ("fs = 16000; t = (0:1599)/fs; tau = 0.05*sin(pi/6)/343; "
       "X = sin(2*pi*1000*(t - (0:3)'*tau)); "
       "[y, pat, info] = beamforming(X, fs, 0.05, 30); ")
assert abs(num(src + "x = max(abs(y));") - 1) < 0.02
assert num(src + "x = info.peakAngleDeg;") == 30
assert abs(num(src + "x = pat(121);")) < 0.01   # 0 dB at +30 deg
assert num(src + "x = numel(y);") == 1600
assert abs(num(src + "x = info.designFrequencyHz;") - 1000) < 20
# Steering to the mirror angle loses most of the amplitude.
src2 = ("fs = 16000; t = (0:1599)/fs; tau = 0.05*sin(pi/6)/343; "
        "X = sin(2*pi*1000*(t - (0:3)'*tau)); "
        "[y, pat, info] = beamforming(X, fs, 0.05, -30); "
        "x = max(abs(y));")
assert num(src2) < 0.7
# MVDR keeps the steered wave and peaks at the same angle.
src3 = ("fs = 16000; t = (0:1599)/fs; tau = 0.05*sin(pi/6)/343; "
        "X = sin(2*pi*1000*(t - (0:3)'*tau)); "
        "[y, pat, info] = beamforming(X, fs, 0.05, 30, "
        "'Method', 'mvdr'); ")
assert num(src3 + "x = info.peakAngleDeg;") == 30
assert num(src3 + "x = max(abs(y));") > 0.9
expect_error("beamforming(sin(1:100), 16000, 0.05, 30);")
expect_error("beamforming(ones(4,100), 16000, 0.05, 120);")
expect_error("beamforming(ones(4,100), 16000, 0.05, 30, "
             "'Method', 'capon');")
print("phase 713 beamforming: all tests passed")
