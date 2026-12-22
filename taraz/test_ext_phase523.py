#!/usr/bin/env python3
"""Phase 523 tests: mixturedesign. Hand-computed / reference values."""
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

# {3,2} lattice: C(4,2)=6 runs, rows sum to 1, vertices present.
src = "[X, info] = mixturedesign(3, 2); "
assert num(src + "x = info.runs;") == 6
X = val(src + "x = X;", "x")
assert all(abs(r.sum() - 1) < 1e-12 for r in X)
assert any(list(r) == [1, 0, 0] for r in X)
assert any(list(r) == [0.5, 0.5, 0] for r in X)
assert num(src + "x = info.scheffeRank;") == 6
# Centroid q=3: 2^3-1=7 runs including (1/3,1/3,1/3).
srcc = "[X, info] = mixturedesign(3, 'Type', 'centroid'); "
assert num(srcc + "x = info.runs;") == 7
# Lower bounds pseudocomponents: min of each column equals L.
srcl = "[X, info] = mixturedesign(3, 2, 'Lower', [0.1 0.2 0.1]); "
Xl = val(srcl + "x = X;", "x")
assert all(abs(Xl.min(axis=0)[j] - [0.1, 0.2, 0.1][j]) < 1e-9
           for j in range(3))
assert all(abs(r.sum() - 1) < 1e-12 for r in Xl)
# Extreme vertices L=0.1 U=0.6: 6 vertices (perms of .6,.3,.1),
# 6 edge midpoints, 1 centroid = 13 runs, all within bounds.
srce = ("[X, info] = mixturedesign(3, 'Type', 'extreme', "
        "'Lower', [0.1 0.1 0.1], 'Upper', [0.6 0.6 0.6]); ")
assert num(srce + "x = info.runs;") == 13
Xe = val(srce + "x = X;", "x")
assert Xe.min() >= 0.1 - 1e-9 and Xe.max() <= 0.6 + 1e-9
assert any(all(abs(a - b) < 1e-9 for a, b in zip(sorted(r), [0.1, 0.3, 0.6])) for r in Xe)
# Axial q=3: centroid + 3 axial = 4 runs.
assert num("[X, i] = mixturedesign(3, 'Type', 'axial'); x = i.runs;") == 4
expect_error("[X, i] = mixturedesign(3, 2, 'Lower', [0.5 0.5 0.5]);")
expect_error("[X, i] = mixturedesign(3, 2, 'Upper', [0.6 0.6 0.6]);")
expect_error("[X, i] = mixturedesign(1, 2);")
print("phase 523 mixturedesign: all tests passed")
