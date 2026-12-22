#!/usr/bin/env python3
"""Phase 707 tests: speechrecog. MFCC+DTW template anchors."""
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

# A 450 Hz utterance is far closer in MFCC space to the 440 Hz
# template than to the 880 Hz one.
src = ("fs = 8000; t = (0:3999)/fs; "
       "T = [sin(2*pi*440*t); sin(2*pi*880*t)]; "
       "[lab, dist, info] = speechrecog(sin(2*pi*450*t), fs, T); ")
assert num(src + "x = lab;") == 1
assert num(src + "x = dist(1);") < num(src + "x = dist(2);") / 2
assert num(src + "x = info.margin;") > 0
assert num(src + "x = info.frameCount;") > 10
# An exact copy of a template has DTW distance zero.
src2 = ("fs = 8000; t = (0:3999)/fs; "
        "T = [sin(2*pi*440*t); sin(2*pi*880*t)]; "
        "[lab, dist] = speechrecog(sin(2*pi*880*t), fs, T, "
        "'Labels', [10 20]); ")
assert num(src2 + "x = lab;") == 20
assert num(src2 + "x = dist(2);") < 1e-9
expect_error("speechrecog(zeros(1,4000), 8000, ones(2,4000));")
expect_error("speechrecog(sin(1:100), 100, ones(2,100));")
expect_error("speechrecog(sin(1:4000), 8000, ones(2,4000), "
             "'Labels', [1]);")
print("phase 707 speechrecog: all tests passed")
