#!/usr/bin/env python3
"""Phase 609 tests: streamplot. Hand-computed expected values."""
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

# Uniform flow (1,0): straight line from (-2,0) to the right
# boundary, length ~4, stop reason 1 (boundary), y stays 0.
src = ("[lines, info] = streamplot(-2:0.5:2, -2:0.5:2, ones(9), "
       "zeros(9), 'Seeds', [-2 0]); ")
assert abs(num(src + "x = info.summary(1, 5);") - 4) < 0.05
assert num(src + "x = info.summary(1, 8);") == 1
assert num(src + "L = lines{1}; x = max(abs(L(:, 2)));") < 1e-12
assert num(src + "x = info.summary(1, 6);") > 1.9
# Backward direction from (2,0) reaches the left boundary.
src = ("[lines, info] = streamplot(-2:0.5:2, -2:0.5:2, ones(9), "
       "zeros(9), 'Seeds', [2 0], 'Direction', 'backward'); ")
assert num(src + "x = info.summary(1, 6);") < -1.9
# Solid rotation: RK4 keeps radius ~1 and 628 steps of 0.01
# (arc ~2*pi) return near the seed (1,0).
src = ("[X, Y] = meshgrid(-2:0.5:2); "
       "[lines, info] = streamplot(-2:0.5:2, -2:0.5:2, -Y, X, "
       "'Seeds', [1 0], 'Step', 0.01, 'MaxSteps', 628); ")
dev = num(src + "L = lines{1}; "
                "x = max(abs(sqrt(L(:,1).^2 + L(:,2).^2) - 1));")
assert dev < 0.01
assert abs(num(src + "x = info.summary(1, 6);") - 1) < 0.05
assert abs(num(src + "x = info.summary(1, 7);")) < 0.05
assert num(src + "x = info.summary(1, 8);") == 3
# Zero field: stagnation, one point, reason 2.
src = ("[lines, info] = streamplot(-2:0.5:2, -2:0.5:2, zeros(9), "
       "zeros(9), 'Seeds', [0 0]); ")
assert num(src + "x = info.summary(1, 4);") == 1
assert num(src + "x = info.summary(1, 8);") == 2
# SeedGrid 3x2 gives six lines.
src = ("[lines, info] = streamplot(-2:0.5:2, -2:0.5:2, ones(9), "
       "zeros(9), 'SeedGrid', [3 2]); ")
assert num(src + "x = size(info.summary, 1);") == 6
expect_error("[l, i] = streamplot(-2:0.5:2, -2:0.5:2, ones(9), "
             "zeros(9), 'Seeds', [5 0]);")
expect_error("[l, i] = streamplot(-2:0.5:2, -2:0.5:2, ones(9), "
             "zeros(9), 'Direction', 'up');")
print("phase 609 streamplot: all tests passed")
