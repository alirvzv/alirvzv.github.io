#!/usr/bin/env python3
"""Phase 608 tests: quiverdata. Hand-computed expected values."""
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

# Solid rotation U=-y, V=x on -1:1: curl exactly 2, divergence 0,
# max speed sqrt(2) at a corner, one stagnation point at the centre.
src = ("[arrows, info] = quiverdata(-1:1, -1:1, "
       "[1 1 1; 0 0 0; -1 -1 -1], [-1 0 1; -1 0 1; -1 0 1]); ")
assert abs(num(src + "x = info.meanCurl;") - 2) < 1e-12
assert abs(num(src + "x = info.meanDivergence;")) < 1e-12
assert abs(num(src + "x = info.maxMagnitude;") - math.sqrt(2)) < 1e-12
assert num(src + "x = info.stagnationCount;") == 1
assert abs(num(src + "x = max(abs(arrows(:, 9)));")) < 1e-12
assert abs(num(src + "x = min(arrows(:, 10));") - 2) < 1e-12
# Source U=x, V=y: divergence exactly 2, curl 0.
src = ("[arrows, info] = quiverdata(-1:1, -1:1, "
       "[-1 0 1; -1 0 1; -1 0 1], [-1 -1 -1; 0 0 0; 1 1 1]); ")
assert abs(num(src + "x = info.meanDivergence;") - 2) < 1e-12
assert abs(num(src + "x = info.meanCurl;")) < 1e-12
# Auto scale: longest arrow is 0.9 of the unit grid spacing.
src = ("[arrows, info] = quiverdata(-1:1, -1:1, "
       "[1 1 1; 0 0 0; -1 -1 -1], [-1 0 1; -1 0 1; -1 0 1]); ")
longest = num(src + "x = max(sqrt((arrows(:,5)-arrows(:,1)).^2 "
                    "+ (arrows(:,6)-arrows(:,2)).^2));")
assert abs(longest - 0.9) < 1e-12
# Normalize: every non-zero arrow has length 0.9.
src = ("[arrows, info] = quiverdata(-1:1, -1:1, "
       "[1 1 1; 0 0 0; -1 -1 -1], [-1 0 1; -1 0 1; -1 0 1], "
       "'Normalize', 1); ")
lens = val(src + "x = sqrt((arrows(:,5)-arrows(:,1)).^2 "
                 "+ (arrows(:,6)-arrows(:,2)).^2);", "x").ravel()
assert all(abs(v - 0.9) < 1e-12 or v == 0 for v in lens)
# Mean kinetic energy of the rotation field: speeds^2 are
# [2 1 2; 1 0 1; 2 1 2], mean 12/9, half is 2/3.
src = ("[arrows, info] = quiverdata(-1:1, -1:1, "
       "[1 1 1; 0 0 0; -1 -1 -1], [-1 0 1; -1 0 1; -1 0 1]); ")
assert abs(num(src + "x = info.meanKineticEnergy;") - 2 / 3) < 1e-12
expect_error("[a, i] = quiverdata(-1:1, -1:1, ones(2), ones(3));")
expect_error("[a, i] = quiverdata(-1:1, -1:1, ones(3), ones(3), "
             "'Scale', 0);")
print("phase 608 quiverdata: all tests passed")
