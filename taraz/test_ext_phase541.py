#!/usr/bin/env python3
"""Phase 541 tests: promethee. Hand-computed expected values."""
import math

from mr import run_source, EvalError


def val(src, var):
    return run_source(src).env[var]


def expect_error(src):
    try:
        run_source(src)
    except EvalError:
        return
    raise AssertionError(f"expected EvalError: {src}")

# Usual preference, X = [10 0; 9 9; 0 10], w = [0.6 0.4], benefit.
# pi(A,B)=0.6, pi(B,A)=0.4, pi(A,C)=0.6, pi(C,A)=0.4,
# pi(B,C)=0.6, pi(C,B)=0.4.
# phi+ = [0.6, 0.5, 0.4], phi- = [0.4, 0.5, 0.6], phi = [0.2, 0, -0.2].
src = "[phi, info] = promethee([10 0; 9 9; 0 10], [0.6 0.4], [1 1]); "
phi = val(src + "x = phi;", "x").ravel()
assert all(abs(a - b) < 1e-12 for a, b in zip(phi, [0.2, 0, -0.2]))
plus = val(src + "x = info.phiPlus;", "x").ravel()
minus = val(src + "x = info.phiMinus;", "x").ravel()
assert all(abs(a - b) < 1e-12 for a, b in zip(plus, [0.6, 0.5, 0.4]))
assert all(abs(a - b) < 1e-12 for a, b in zip(minus, [0.4, 0.5, 0.6]))
ranking = val(src + "x = info.ranking;", "x").ravel()
assert list(ranking) == [1.0, 2.0, 3.0]
pi = val(src + "x = info.preferenceIndex;", "x")
assert abs(pi[0, 1] - 0.6) < 1e-12 and abs(pi[2, 1] - 0.4) < 1e-12
# No incomparability: phi+ and phi- order consistently.
inc = val(src + "x = info.incomparable;", "x")
assert not inc.any()
# Linear preference, one criterion: X = [10; 6], q=0, p=8.
# P(A,B) = 4/8 = 0.5, phi = [0.5, -0.5].
src = ("[phi, info] = promethee([10; 6], 1, 1, 'Preference', "
       "'linear', 'Q', 0, 'P', 8); ")
phi = val(src + "x = phi;", "x").ravel()
assert abs(phi[0] - 0.5) < 1e-12 and abs(phi[1] + 0.5) < 1e-12
# Level preference with q=1, p=5: difference 4 -> 0.5.
src = ("[phi, info] = promethee([10; 6], 1, 1, 'Preference', "
       "'level', 'Q', 1, 'P', 5); ")
phi = val(src + "x = phi;", "x").ravel()
assert abs(phi[0] - 0.5) < 1e-12
# Gaussian sigma=2: P = 1 - exp(-16/8) = 1 - exp(-2).
src = ("[phi, info] = promethee([10; 6], 1, 1, 'Preference', "
       "'gaussian', 'P', 2); ")
phi = val(src + "x = phi;", "x").ravel()
assert abs(phi[0] - (1 - math.exp(-2))) < 1e-12
# Incomparability: A strong on heavy criterion but crushed on light
# one vs B and C... construct: w=[0.5 0.5], X=[10 0; 9 9; 0 10] usual:
# pi symmetric halves -> phi+ all 0.5, no incomparability.  Use
# linear p=10: differences matter.  A=[10 0], B=[6 6], C=[5 5].
# pi(A,B)=0.5*0.4=0.2, pi(B,A)=0.5*0.6=0.3, pi(A,C)=0.25,
# pi(C,A)=0.25, pi(B,C)=0.1, pi(C,B)=0.
# phi+ = [0.225, 0.2, 0.125], phi- = [0.275, 0.1, 0.175]:
# A vs B: phi+ higher, phi- higher -> incomparable.
src = ("[phi, info] = promethee([10 0; 6 6; 5 5], [0.5 0.5], [1 1], "
       "'Preference', 'linear', 'P', 10); ")
plus = val(src + "x = info.phiPlus;", "x").ravel()
minus = val(src + "x = info.phiMinus;", "x").ravel()
assert all(abs(a - b) < 1e-12
           for a, b in zip(plus, [0.225, 0.2, 0.125]))
assert all(abs(a - b) < 1e-12
           for a, b in zip(minus, [0.275, 0.1, 0.175]))
inc = val(src + "x = info.incomparable;", "x")
assert inc[0, 1] and inc[1, 0]
expect_error("[phi, i] = promethee([10; 6], 1, 1, 'Preference', "
             "'linear', 'Q', 5, 'P', 5);")
expect_error("[phi, i] = promethee([10; 6], 1, 1, 'Preference', "
             "'bogus');")
print("phase 541 promethee: all tests passed")
