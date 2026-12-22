#!/usr/bin/env python3
"""Phase 361 tests: stft/mfcc. Hand-computed DFT values."""
import math

from mr import run_source, EvalError


def val(src, var="x"):
    return run_source(src).env[var]


def num(src, var="x"):
    return float(val(src, var)[0, 0])


def expect_error(src):
    try:
        run_source(src)
    except EvalError:
        return
    raise AssertionError(f"expected EvalError: {src}")

# Constant signal, win=4: Hann w=[0,.75,.75,0]; rFFT of [.0,.75,.75,0]:
# X0=1.5, X1=.75*exp(-i pi/2)+.75*exp(-i pi)= -.75-.75i, |X1|=1.06066, X2=0
src = "[S,f,t]=stft([1 1 1 1], 8000, 4, 4); "
assert abs(num(src + "x=real(S(1,1));") - 1.5) < 1e-12
assert abs(num(src + "x=abs(S(2,1));") - 0.75 * math.sqrt(2)) < 1e-12
assert abs(num(src + "x=abs(S(3,1));")) < 1e-12
assert num(src + "x=f(2);") == 2000.0
assert abs(num(src + "x=t(1);") - 2 / 8000) < 1e-15
# 440 Hz sine at fs=8000, win=256: peak bin near 440/31.25=14.08 -> row 15
src = "[S,f,t]=stft(sin(2*pi*440*(0:7999)/8000),8000,256,128); "
assert num(src + "x=find(abs(S(:,10))==max(abs(S(:,10))));") == 15
assert num(src + "x=size(S,2);") == 1 + (8000 - 256) // 128
# mfcc: 1 s at 8 kHz -> frames 1+(8000-200)//80 = 98, 13 coeffs
src = "C=mfcc(sin(2*pi*440*(0:7999)/8000),8000); "
assert num(src + "x=size(C,1);") == 13
assert num(src + "x=size(C,2);") == 98
assert num(src + "x=all(all(isfinite(C)));") == 1
# Silence: log energies all log(1e-12) -> c0 = 26*log(1e-12), rest 0
src = "C=mfcc(zeros(1,8000),8000); "
assert abs(num(src + "x=C(1,1);") - 26 * math.log(1e-12)) < 1e-6
assert abs(num(src + "x=max(abs(C(2:end,1)));")) < 1e-9
# Different pitch -> different coefficients
a = num("C=mfcc(sin(2*pi*220*(0:7999)/8000),8000); x=C(2,50);")
b = num("C=mfcc(sin(2*pi*1760*(0:7999)/8000),8000); x=C(2,50);")
assert abs(a - b) > 0.1
expect_error("C=mfcc([1 2], -8000);")
expect_error("C=mfcc([1 2], 8000, 30, 26);")
expect_error("[S,f,t]=stft([], 8000);")
print("phase 361 mfcc/stft: all tests passed")
