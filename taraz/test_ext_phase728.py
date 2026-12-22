#!/usr/bin/env python3
"""Phase 728 tests: teleop. Hand-computed expected values."""
import math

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


# Delay margin by hand: Kp=4, Kd=0, J=1, b=0.  L = 4/s^2 crosses
# 0 dB at w=2 with phase -180, so phase margin and delay margin 0.
src = ("[t, m, s, info] = teleop(0, 'Kp', 4, 'Kd', 0, "
       "'Damping', 0, 'Duration', 3); ")
assert abs(num(src + "x = info.crossoverFreq;") - 2) < 1e-6
assert abs(num(src + "x = info.delayMargin;")) < 1e-9
# Derivative action buys delay margin.
assert num("[t, m, s, info] = teleop(0, 'Kp', 20, 'Kd', 4); "
           "x = info.delayMargin;") > 0.1
# No delay: the slave tracks the step and settles.
src2 = "[t, m, s, info] = teleop(0, 'Duration', 6); "
assert abs(num(src2 + "x = s(end);") - 1) < 0.01
# Delay beyond the margin destabilises the direct loop: error at
# the end is far larger than the step itself.
margin = num("[t, m, s, info] = teleop(0); x = info.delayMargin;")
bad_delay = margin * 2
src3 = (f"[t, m, s, info] = teleop({bad_delay!r}, "
        "'Duration', 8); ")
assert bool(val(src3 + "x = info.stableByMargin;", "x")[0, 0]) \
    is False
assert num(src3 + "x = info.maxError;") > 1
# Smith predictor at the same delay tracks like the delay-free
# loop: RMS error far below the direct loop's.
src4 = (f"[t, m, s, info] = teleop({bad_delay!r}, "
        "'Duration', 8, 'Method', 'smith'); ")
assert abs(num(src4 + "x = s(end);") - 1) < 0.05
assert num(src4 + "x = info.rmsError;") \
    < num(src3 + "x = info.rmsError;") / 5
# Sine tracking degrades with delay.
fast = num("[t, m, s, info] = teleop(0, 'Trajectory', 'sine', "
           "'Duration', 10); x = info.rmsError;")
slow = num("[t, m, s, info] = teleop(0.3, 'Trajectory', 'sine', "
           "'Duration', 10); x = info.rmsError;")
assert slow > fast
expect_error("teleop(-0.1);")
expect_error("teleop(0.1, 'Method', 'wave');")
expect_error("teleop(0.1, 'Kp', 0);")
print("phase 728 teleop: all tests passed")
