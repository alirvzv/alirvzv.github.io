#!/usr/bin/env python3
"""Phase 540 tests: electre. Hand-computed expected values."""
from mr import run_source, EvalError


def val(src, var):
    return run_source(src).env[var]


def expect_error(src):
    try:
        run_source(src)
    except EvalError:
        return
    raise AssertionError(f"expected EvalError: {src}")

# X = [10 0; 9 9; 0 10] (A, B, C), w = [0.6 0.4], both benefit.
# Concordance: C(A,B)=0.6, C(B,A)=0.4, C(A,C)=0.6, C(C,A)=0.4,
# C(B,C)=0.6, C(C,B)=0.4.
# Discordance (ranges 10, 10): D(A,B)=0.9, D(B,A)=0.1, D(A,C)=1,
# D(C,A)=1, D(B,C)=0.1, D(C,B)=0.9.
src = ("[kernel, info] = electre([10 0; 9 9; 0 10], [0.6 0.4], "
       "[1 1], 0.6, 0.5); ")
conc = val(src + "x = info.concordance;", "x")
assert abs(conc[0, 1] - 0.6) < 1e-12
assert abs(conc[1, 0] - 0.4) < 1e-12
assert abs(conc[1, 2] - 0.6) < 1e-12
assert abs(conc[2, 1] - 0.4) < 1e-12
disc = val(src + "x = info.discordance;", "x")
assert abs(disc[0, 1] - 0.9) < 1e-12
assert abs(disc[1, 0] - 0.1) < 1e-12
assert abs(disc[0, 2] - 1.0) < 1e-12
assert abs(disc[1, 2] - 0.1) < 1e-12
# Thresholds c=0.6, d=0.5: only B outranks C.  Kernel = {A, B}.
out = val(src + "x = info.outranking;", "x")
assert out[1, 2] and not out[0, 1] and not out[0, 2]
assert not out[2, 0] and not out[2, 1] and not out[1, 0]
kernel = val(src + "x = kernel;", "x").ravel()
assert list(kernel) == [1.0, 2.0]
net = val(src + "x = info.netOutranking;", "x").ravel()
assert list(net) == [0.0, 1.0, -1.0]
# Dominant alternative outranks everyone at default thresholds.
src = "[kernel, info] = electre([10 10; 5 5; 1 9], [0.5 0.5], [1 1]); "
kernel = val(src + "x = kernel;", "x").ravel()
assert list(kernel) == [1.0]
# Cost criterion: X = [10 5; 8 3], types [1 -1], w [0.6 0.4].
# A better on benefit only: C(A,B)=0.6; B better on cost: C(B,A)=0.4.
# D(A,B): cost shortfall (5-3)/range2 = 1.  D(B,A): (10-8)/2 = 1.
src = "[kernel, info] = electre([10 5; 8 3], [0.6 0.4], 'bc', 0.6, 0.5); "
conc = val(src + "x = info.concordance;", "x")
assert abs(conc[0, 1] - 0.6) < 1e-12 and abs(conc[1, 0] - 0.4) < 1e-12
disc = val(src + "x = info.discordance;", "x")
assert abs(disc[0, 1] - 1) < 1e-12 and abs(disc[1, 0] - 1) < 1e-12
kernel = val(src + "x = kernel;", "x").ravel()
assert list(kernel) == [1.0, 2.0]  # veto blocks both directions
expect_error("[k, i] = electre([10 0; 9 9], [0.6 0.4], [1 1], 1.5, 0.5);")
expect_error("[k, i] = electre([10 0; 9 9], [0.6], [1 1]);")
print("phase 540 electre: all tests passed")
