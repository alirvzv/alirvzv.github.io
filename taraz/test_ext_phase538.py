#!/usr/bin/env python3
"""Phase 538 tests: ahp2. Hand-computed expected values."""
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

# Criteria [1 2; 1/2 1] -> w = [2/3, 1/3].  Alternatives under c1
# [1 3; 1/3 1] -> [3/4, 1/4]; under c2 [1 1/2; 2 1] -> [1/3, 2/3].
# Global: alt1 = 2/3*3/4 + 1/3*1/3 = 1/2 + 1/9 = 11/18;
# alt2 = 2/3*1/4 + 1/3*2/3 = 1/6 + 2/9 = 7/18.
src = ("[scores, info] = ahp2([1 2; 0.5 1], "
       "{[1 3; 1/3 1], [1 0.5; 2 1]}); ")
scores = val(src + "x = scores;", "x").ravel()
assert abs(scores[0] - 11 / 18) < 1e-12
assert abs(scores[1] - 7 / 18) < 1e-12
assert abs(sum(scores) - 1) < 1e-12
ranking = val(src + "x = info.ranking;", "x").ravel()
assert list(ranking) == [1.0, 2.0]
crs = val(src + "x = info.consistencyRatios;", "x").ravel()
assert all(abs(c) < 1e-12 for c in crs)  # all 2x2 are consistent
assert bool(val(src + "x = info.isConsistent;", "x")[0, 0]) is True
cw = val(src + "x = info.criteriaWeights;", "x").ravel()
assert abs(cw[0] - 2 / 3) < 1e-12
local = val(src + "x = info.localWeights;", "x")
assert abs(local[0, 0] - 0.75) < 1e-12
assert abs(local[1, 1] - 2 / 3) < 1e-12
# Perfectly consistent 3x3: weights proportional to [4, 2, 1].
src = "[w, info] = ahp2([1 2 4; 0.5 1 2; 0.25 0.5 1]); "
w = val(src + "x = w;", "x").ravel()
assert all(abs(a - b) < 1e-12 for a, b in zip(w, [4/7, 2/7, 1/7]))
assert abs(num(src + "x = info.CR;")) < 1e-12
assert abs(num(src + "x = info.lambdaMax;") - 3) < 1e-12
geo = val(src + "x = info.geometricWeights;", "x").ravel()
assert all(abs(a - b) < 1e-12 for a, b in zip(geo, [4/7, 2/7, 1/7]))
# Strongly inconsistent cycle: 1 >> 2, 2 >> 3, but 1 ~ 3.
# CR must exceed 0.1 (in a 3x3 every judgment deviates equally).
src = "[w, info] = ahp2([1 9 1; 1/9 1 9; 1 1/9 1]); "
assert num(src + "x = info.CR;") > 0.1
assert bool(val(src + "x = info.isConsistent;", "x")[0, 0]) is False
assert num(src + "x = info.worstDeviation;") > 1.4
# Consistent 4x4 from weights [8 4 2 1] with a14 corrupted 8 -> 1:
# the (1,4) judgment is the unique worst offender, CR ~ 0.216.
src = ("[w, info] = ahp2([1 2 4 1; 0.5 1 2 4; 0.25 0.5 1 2; "
       "1 0.25 0.5 1]); ")
pair = val(src + "x = info.worstPair;", "x").ravel()
assert list(pair) == [1.0, 4.0]
assert abs(num(src + "x = info.CR;") - 0.216) < 0.01
expect_error("[scores, info] = ahp2([1 2; 0.5 1], {[1 3; 1/3 1]});")
expect_error("[w, info] = ahp2([1 2; 0.4 1]);")
expect_error("[w, info] = ahp2([1 -2; -0.5 1]);")
print("phase 538 ahp2: all tests passed")
