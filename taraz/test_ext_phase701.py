#!/usr/bin/env python3
"""Phase 701 tests: facerecog. Hand-computed eigenface anchors."""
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

# Two classes on orthogonal axes; test points sit between the two
# training faces of their class, so labels are forced.
src = ("X = [1 0 0 0; 0.9 0.1 0 0; 0 0 1 0; 0 0.1 0.9 0]; "
       "[lab, dist, info] = facerecog(X, [1;1;2;2], "
       "[0.95 0.05 0 0; 0 0 0.95 0.05]); ")
assert num(src + "x = lab(1);") == 1
assert num(src + "x = lab(2);") == 2
# Nearest training face of point 1 is [1 0 0 0] or [0.9 0.1 0 0],
# both at distance sqrt(0.05^2+0.05^2) in the full space, and the
# k=3 subspace is the whole centred span, so dist keeps that value.
assert abs(num(src + "x = dist(1);") - 0.0707107) < 1e-4
assert num(src + "x = info.explainedVariance;") > 0.999
assert num(src + "x = info.components;") == 3
assert num(src + "x = info.trainCount;") == 4
# Point 1 lies in the face space: reconstruction residual ~ 0.
assert num(src + "x = info.residual(1);") < 1e-9
# An exact training face recognises itself at distance zero.
src2 = ("X = [1 0 0 0; 0.9 0.1 0 0; 0 0 1 0; 0 0.1 0.9 0]; "
        "[lab, dist] = facerecog(X, [7;7;9;9], [0 0 1 0]); ")
assert num(src2 + "x = lab;") == 9
assert num(src2 + "x = dist;") < 1e-9
# One component explains strictly less than all three.
src3 = ("X = [1 0 0 0; 0.9 0.1 0 0; 0 0 1 0; 0 0.1 0.9 0]; "
        "[lab, dist, info] = facerecog(X, [1;1;2;2], [1 0 0 0], "
        "'Components', 1); x = info.explainedVariance;")
assert 0 < num(src3) < 1
expect_error("facerecog([1 0; 0 1], [1], [1 0]);")
expect_error("facerecog([1 0; 0 1], [1;2], [1 0 0]);")
expect_error("facerecog([1 0; 0 1], [1;2], [1 0], 'Components', 5);")
print("phase 701 facerecog: all tests passed")
