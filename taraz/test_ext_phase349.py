#!/usr/bin/env python3
"""Phase 349 tests: fitcgp (fitcknn already in core)."""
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


# Symmetric two clusters: midpoint probability exactly 1/2 by
# symmetry; near a cluster the right class dominates; far away the
# probability returns to 1/2 (honest uncertainty).
src = ("mdl = fitcgp([-0.5;0;0.5;4.5;5;5.5], [1;1;1;2;2;2], "
       "'Standardize', false, 'LengthScale', 1); ")
assert abs(num(src + "[l, p] = predictGP(mdl, 2.5); x = p(2);")
           - 0.5) < 1e-6
assert num(src + "x = predictGP(mdl, 0);") == 1
assert num(src + "x = predictGP(mdl, 5);") == 2
# SigmaF=1 bounds the latent scale: p ~ 0.68 at a cluster centre,
# and a larger amplitude sharpens it (checked separately below).
assert 0.65 < num(src + "[l, p] = predictGP(mdl, 0); x = p(1);") < 0.72
srcsf = ("mdl = fitcgp([-0.5;0;0.5;4.5;5;5.5], [1;1;1;2;2;2], "
         "'Standardize', false, 'SigmaF', 3); ")
assert num(srcsf + "[l, p] = predictGP(mdl, 0); x = p(1);") > 0.8
assert abs(num(src + "[l, p] = predictGP(mdl, 100); x = p(2);")
           - 0.5) < 0.01
prob = val(src + "[l, p] = predictGP(mdl, [0;5]); x = p;", "x")
assert all(abs(float(prob[i].sum()) - 1.0) < 1e-9 for i in range(2))
assert num(src + "x = mdl.LogMarginalLikelihood;") < 0
# Three clusters one-vs-rest.
X3 = "[0 0; 0 1; 1 0; 9 0; 9 1; 8 0; 0 9; 1 9; 0 8]"
y3 = "[1;1;1;2;2;2;3;3;3]"
src3 = f"mdl = fitcgp({X3}, {y3}); "
assert num(src3 + "x = predictGP(mdl, [9 0]);") == 2
assert num(src3 + "x = predictGP(mdl, [0 9]);") == 3
assert num(src3 + "x = predictGP(mdl, [0 0]);") == 1
# ARD length scales.
srcard = ("mdl = fitcgp([0 0; 0 5; 5 0; 5 5], [1;1;2;2], "
          "'LengthScale', [1 10]); ")
assert num(srcard + "x = predictGP(mdl, [5 2]);") == 2
expect_error("mdl = fitcgp([0;1], [1;1]);")
expect_error("mdl = fitcgp([0;1;5;6], [1;1;2;2], 'SigmaF', 0);")
expect_error("mdl = fitcgp([0 0;1 1;5 5;6 6], [1;1;2;2], "
             "'LengthScale', [1 2 3]);")
expect_error(src + "l = predictGP(mdl, [1 2; 3 4]);")
print("phase 349 fitcgp: all tests passed")
