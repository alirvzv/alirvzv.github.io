#!/usr/bin/env python3
"""Phase 708 tests: speakerid. Known fundamental frequencies."""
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

# Speaker 1: 120 Hz harmonic stack; speaker 2: 220 Hz.  The test
# voice at 125 Hz belongs to speaker 1, and autocorrelation pitch
# must read back the true fundamentals.
src = ("fs = 8000; t = (0:7999)/fs; "
       "E = [sin(2*pi*120*t)+0.5*sin(2*pi*240*t); "
       "sin(2*pi*220*t)+0.5*sin(2*pi*440*t)]; "
       "[lab, scores, info] = speakerid("
       "sin(2*pi*125*t)+0.5*sin(2*pi*250*t), fs, E); ")
assert num(src + "x = lab;") == 1
assert num(src + "x = scores(1);") > num(src + "x = scores(2);")
assert abs(num(src + "x = info.pitchHz;") - 125) < 2
assert abs(num(src + "x = info.enrollPitchHz(1);") - 120) < 2
assert abs(num(src + "x = info.enrollPitchHz(2);") - 220) < 3
# An exact enrolled voice identifies itself.
src2 = ("fs = 8000; t = (0:7999)/fs; "
        "E = [sin(2*pi*120*t)+0.5*sin(2*pi*240*t); "
        "sin(2*pi*220*t)+0.5*sin(2*pi*440*t)]; "
        "[lab, scores] = speakerid("
        "sin(2*pi*220*t)+0.5*sin(2*pi*440*t), fs, E, "
        "'Labels', [5 6]); ")
assert num(src2 + "x = lab;") == 6
expect_error("speakerid(zeros(1,8000), 8000, ones(2,8000));")
expect_error("speakerid(sin(1:8000), 8000, ones(2,8000), "
             "'Labels', [1 2 3]);")
print("phase 708 speakerid: all tests passed")
