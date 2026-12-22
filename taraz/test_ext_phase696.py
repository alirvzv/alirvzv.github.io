#!/usr/bin/env python3
"""Phase 696 tests: featureeng. Hand-computed transforms."""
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

# Polynomial degree 2, no standardisation: [1 2; 3 4] ->
# x1 x2 x1^2 x1*x2 x2^2 = [1 2 1 2 4; 3 4 9 12 16].
src = ("[Z, info] = featureeng([1 2; 3 4], 'Polynomial', 2, "
       "'Standardize', false); ")
Z = val(src + "x = Z;", "x")
assert (Z == [[1, 2, 1, 2, 4], [3, 4, 9, 12, 16]]).all(), Z
names = val(src + "x = info.names;", "x")
assert names.shape == (5, 1)
# Standardisation: columns mean 0, std 1 (population).
src2 = "[Z, info] = featureeng([1 10; 2 20; 3 30; 4 40]); "
Z2 = val(src2 + "x = Z;", "x")
assert abs(Z2.mean(0)).max() < 1e-12
assert abs(Z2.std(0) - 1).max() < 1e-12
# Median imputation: [1; NaN; 3] fills 2.
src3 = ("[Z, info] = featureeng([1; NaN; 3], 'Standardize', false); ")
assert num(src3 + "x = Z(2);") == 2
assert num(src3 + "x = info.missing;") == 1
assert num(src3 + "x = info.imputeValues(1);") == 2
# Signed log: log1p(3) and -log1p(3).
src4 = ("[Z, info] = featureeng([3; -3], 'Log', true, "
        "'Standardize', false); ")
assert abs(num(src4 + "x = Z(1);") - math.log(4)) < 1e-12
assert abs(num(src4 + "x = Z(2);") + math.log(4)) < 1e-12
# Winsorise: 1..100 with Clip 0.05 caps at the 5%/95% quantiles
# 5.95 and 95.05 (linear interpolation).
src5 = ("[Z, info] = featureeng((1:100)', 'Clip', 0.05, "
        "'Standardize', false); ")
assert abs(num(src5 + "x = min(Z);") - 5.95) < 1e-9
assert abs(num(src5 + "x = max(Z);") - 95.05) < 1e-9
expect_error("featureeng([1 2], 'Polynomial', 3);")
expect_error("featureeng([NaN; NaN]);")
expect_error("featureeng([1 2], 'Clip', 0.5);")
print("phase 696 featureeng: all tests passed")
