#!/usr/bin/env python3
"""Phase 521 tests: doe_full. Hand-computed / reference values."""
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

# Full 2^3: 8 runs, standard order A fastest, resolution Inf.
src = "[X, info] = doe_full(3); "
assert num(src + "x = info.runs;") == 8
X = val(src + "x = X;", "x")
assert list(X[0]) == [-1, -1, -1] and list(X[1]) == [1, -1, -1]
assert list(X[7]) == [1, 1, 1]
assert math.isinf(num(src + "x = info.resolution;"))
assert abs(num(src + "x = info.dEfficiencyMain;") - 100) < 1e-6
# 2^(4-1): D=ABC, resolution IV, defining I=ABCD, aliases AB=CD etc.
src4 = "[X, info] = doe_full(4, 'Fraction', 1); "
assert num(src4 + "x = info.runs;") == 8
assert num(src4 + "x = info.resolution;") == 4
assert val(src4 + "x = info.generators;", "x") == "D = ABC"
assert val(src4 + "x = info.definingRelation;", "x") == "I = ABCD"
X4 = val(src4 + "x = X;", "x")
assert all(abs(X4[i, 3] - X4[i, 0] * X4[i, 1] * X4[i, 2]) < 1e-12
           for i in range(8))
# 2^(5-2) max resolution III; 2^(6-2) resolution IV (textbook).
assert num("[X, info] = doe_full(5, 'Fraction', 2); x = info.resolution;") == 3
assert num("[X, info] = doe_full(6, 'Fraction', 2); x = info.resolution;") == 4
# Center points and replicates add rows; seed keeps the same design set.
src5 = "[X, info] = doe_full(3, 'Center', 2, 'Replicates', 2); "
assert num(src5 + "x = info.runs;") == 18
src6 = "[X, info] = doe_full(3, 'Seed', 7); "
X6 = val(src6 + "x = X;", "x")
assert sorted(map(tuple, X6.tolist())) == sorted(map(tuple, X.tolist()))
expect_error("[X, i] = doe_full(1);")
expect_error("[X, i] = doe_full(4, 'Fraction', 3);")
print("phase 521 doe_full: all tests passed")
