#!/usr/bin/env python3
"""Phase 415 tests: postpred. Hand-computed p-values."""
import numpy as np

from mr import run_source, EvalError


def val(src, var):
    return run_source(src).env[var]


def expect_error(src):
    try:
        run_source(src)
    except EvalError:
        return
    raise AssertionError(f"expected EvalError: {src}")


# Observed y = [-1, 0, 1]: mean 0, sd 1, min -1, max 1, range 2,
# skewness 0, autocorr1 = (0 + 0)/2 = 0, fracAboveMedian = 1/3.
# Replicates: 10 rows, five equal to [-1 0 1] (all stats equal to
# observed) and five equal to [1 2 3] (mean 2, sd 1, min 1, max 3,
# range 2, skewness 0, autocorr1 0, fracAboveMedian 1).
# So p(mean) = 10/10 = 1, p(sd) = 1, p(min) = 1, p(max) = 1,
# p(range) = 1, p(skew) = 1, p(ac1) = 1, p(frac) = 1, while
# mid-p(mean) = 5/10 + 0.5*5/10 = 0.75.
src = ("y = [-1; 0; 1]; "
       "yRep = [repmat([-1 0 1], 5, 1); repmat([1 2 3], 5, 1)]; "
       "[p, info] = postpred(y, yRep); ")
p = val(src + "x = p;", "x").ravel()
assert len(p) == 8
assert np.allclose(p, 1.0)
mid = val(src + "x = info.midPValues;", "x").ravel()
assert abs(mid[0] - 0.75) < 1e-15
obs = val(src + "x = info.observed;", "x").ravel()
assert np.allclose(obs, [0, 1, -1, 1, 2, 0, 0, 1 / 3], atol=1e-12)
# Replicates all below: p(mean) = 0 exactly, flagged.
src2 = ("y = [10; 11; 12]; yRep = repmat([-1 0 1], 10, 1); "
        "[p, info] = postpred(y, yRep); ")
p2 = val(src2 + "x = p;", "x").ravel()
assert p2[0] == 0.0 and p2[2] == 0.0 and p2[3] == 0.0
flagged = val(src2 + "x = info.flagged;", "x")
assert "mean" in flagged
# Well-calibrated replicates: p-values strictly inside (0, 1)
# for the mean, and custom discrepancy sum(y.^2) is appended.
src3 = ("rng(5); y = randn(20, 1); yRep = randn(500, 20); "
        "[p, info] = postpred(y, yRep, @(v) sum(v.^2)); ")
p3 = val(src3 + "x = p;", "x").ravel()
assert len(p3) == 9
assert 0 < p3[0] < 1
assert 0 <= p3[8] <= 1
assert "custom" in val(src3 + "x = info.statNames;", "x")
expect_error("[p, i] = postpred([1;2;3], randn(20, 4));")
expect_error("[p, i] = postpred([1;2;3], randn(5, 3));")
print("phase 415 postpred: all tests passed")
