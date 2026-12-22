#!/usr/bin/env python3
"""Phase 714 tests: radar. Hand-computed range and Doppler bins."""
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

# Beat frequency 100 kHz, B=200 MHz, chirp 1 ms:
# R = c*T*fb/(2B) = 299792458*1e-3*1e5/4e8 = 74.95 m.
# Doppler 50 Hz at 24 GHz: v = fd*lambda/2, lambda = 0.01249 m,
# v = 0.312 m/s.  Range bin is c*T*(fs/256)/(2B) = 2.93 m wide and
# the velocity bin is lambda/(2*64*1e-3) = 0.0976 m/s, so the
# detection must land within one bin of the truth, alone.
src = ("X = exp(1j*2*pi*(1e5*(0:255)'/1e6 + 50*(0:63)/1e3)); "
       "[tg, map, info] = radar(X, 1e6, 200e6, 1e-3, 24e9); ")
assert num(src + "x = info.targetCount;") == 1
assert abs(num(src + "x = tg(1,1);") - 74.95) < 2.93
assert abs(num(src + "x = tg(1,2);") - 0.312) < 0.1
assert abs(num(src + "x = tg(1,3);")) < 0.01
# Range resolution c/(2B) = 0.7495 m; map is 256x64.
assert abs(num(src + "x = info.rangeResolution;") - 0.7495) < 0.001
assert num(src + "x = size(map, 1);") == 256
assert num(src + "x = size(map, 2);") == 64
expect_error("radar(ones(4,4), 1e6, 200e6, 1e-3, 24e9);")
expect_error("radar(ones(64,64), -1e6, 200e6, 1e-3, 24e9);")
expect_error("radar(ones(64,64), 1e6, 200e6, 1e-3, 24e9, "
             "'Threshold', 0.5);")
print("phase 714 radar: all tests passed")
