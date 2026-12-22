#!/usr/bin/env python3
"""Phase 522 tests: rsm2. Hand-computed / reference values."""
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

# CCD k=3 rotatable: alpha=8^(1/4)=1.68179, runs 8+6+5=19,
# rotatability ratio exactly 1.
src = "[X, info] = rsm2(3); "
assert num(src + "x = info.runs;") == 19
assert abs(num(src + "x = info.alpha;") - 8 ** 0.25) < 1e-9
assert abs(num(src + "x = info.rotatabilityRatio;") - 1) < 1e-6
assert num(src + "x = info.quadraticTerms;") == 10
# Face-centered: alpha=1, all points in [-1,1], not rotatable.
srcf = "[X, info] = rsm2(3, 'Alpha', 'face'); "
assert num(srcf + "x = info.alpha;") == 1
Xf = val(srcf + "x = X;", "x")
assert abs(Xf).max() <= 1
assert abs(num(srcf + "x = info.rotatabilityRatio;") - 1) > 0.1
# Orthogonal alpha: sqrt((sqrt(F*N)-F)/2), F=8, N=19.
srco = "[X, info] = rsm2(3, 'Alpha', 'orthogonal'); "
assert abs(num(srco + "x = info.alpha;")
           - math.sqrt((math.sqrt(8 * 19) - 8) / 2)) < 1e-9
# Half-fraction CCD k=5: factorial 16, runs 16+10+5=31.
src5 = "[X, info] = rsm2(5, 'Fraction', 1); "
assert num(src5 + "x = info.factorialRuns;") == 16
assert num(src5 + "x = info.runs;") == 31
# Box-Behnken k=3: 12 edge points + 5 center = 17, no corners.
srcb = "[X, info] = rsm2(3, 'Type', 'bbd'); "
assert num(srcb + "x = info.runs;") == 17
Xb = val(srcb + "x = X;", "x")
assert all(sum(1 for v in row if v != 0) <= 2 for row in Xb)
assert set(map(float, Xb.ravel())) <= {-1.0, 0.0, 1.0}
expect_error("[X, i] = rsm2(2, 'Type', 'bbd');")
expect_error("[X, i] = rsm2(3, 'Alpha', 'bogus');")
expect_error("[X, i] = rsm2(9);")
print("phase 522 rsm2: all tests passed")
