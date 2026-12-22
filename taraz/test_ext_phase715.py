#!/usr/bin/env python3
"""Phase 715 tests: sonar. Hand-computed echo ranges c*t/2."""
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

# 5 kHz Hann pulse at fs=48 kHz; echoes start at sample 4800
# (0.1 s -> R = 1500*0.1/2 = 75 m, amplitude 1) and at sample
# 4800+480+4800 = 10080 (0.21 s -> 157.5 m, amplitude 0.5).
src = ("fs = 48000; t = (0:479)/fs; "
       "pulse = sin(2*pi*5000*t) .* hann(480)'; "
       "x = [zeros(1,4800), pulse, zeros(1,4800), 0.5*pulse, "
       "zeros(1,4800)]; "
       "[ranges, amps, info] = sonar(x, fs, pulse); ")
assert num(src + "x = info.echoCount;") == 2
assert abs(num(src + "x = ranges(1);") - 75) < 0.1
assert abs(num(src + "x = ranges(2);") - 157.5) < 0.1
assert abs(num(src + "x = amps(1);") - 1) < 0.01
assert abs(num(src + "x = amps(2);") - 0.5) < 0.01
assert abs(num(src + "x = info.centerFrequencyHz;") - 5000) < 50
# Halving the sound speed halves every range.
src2 = ("fs = 48000; t = (0:479)/fs; "
        "pulse = sin(2*pi*5000*t) .* hann(480)'; "
        "x = [zeros(1,4800), pulse, zeros(1,4800)]; "
        "[ranges, amps] = sonar(x, fs, pulse, 'SoundSpeed', 750); "
        "x = ranges(1);")
assert abs(num(src2) - 37.5) < 0.1
expect_error("sonar(sin(1:1000), 48000, zeros(1,100));")
expect_error("sonar(sin(1:1000), 48000, sin(1:100), "
             "'Threshold', 1.5);")
expect_error("sonar(sin(1:100), 48000, sin(1:200));")
print("phase 715 sonar: all tests passed")
