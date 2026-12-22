#!/usr/bin/env python3
"""Phase 539 tests: topsis. Hand-computed expected values."""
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

# X = [10 5; 8 3], w = [0.6 0.4], types [benefit, cost].
# Column norms sqrt(164), sqrt(34).  Weighted normalized:
# A1 = [6/sqrt(164), 2/sqrt(34)], A2 = [4.8/sqrt(164), 1.2/sqrt(34)].
# Ideal = [A1c1, A2c2], anti = [A2c1, A1c2].
# d+(A1) = 0.8/sqrt(34), d-(A1) = 1.2/sqrt(164).
d_pos1 = 0.8 / math.sqrt(34)
d_neg1 = 1.2 / math.sqrt(164)
c1 = d_neg1 / (d_pos1 + d_neg1)
src = "[closeness, info] = topsis([10 5; 8 3], [0.6 0.4], [1 -1]); "
close = val(src + "x = closeness;", "x").ravel()
assert abs(close[0] - c1) < 1e-12
assert abs(close[1] - (1 - c1)) < 1e-12
ranking = val(src + "x = info.ranking;", "x").ravel()
assert list(ranking) == [2.0, 1.0]  # cheaper alt 2 wins here
ranks = val(src + "x = info.ranks;", "x").ravel()
assert list(ranks) == [2.0, 1.0]
# String types 'bc' give the same result; unnormalized weights too.
src2 = "[closeness, info] = topsis([10 5; 8 3], [3 2], 'bc'); "
close2 = val(src2 + "x = closeness;", "x").ravel()
assert all(abs(a - b) < 1e-12 for a, b in zip(close, close2))
# Dominating alternative: closeness 1, dominated 0.
src = "[closeness, info] = topsis([10 1; 5 5], [0.5 0.5], [1 -1]); "
close = val(src + "x = closeness;", "x").ravel()
assert abs(close[0] - 1) < 1e-12 and abs(close[1]) < 1e-12
# Three alternatives, all benefit, equal weights: [3 0; 0 3; 2 2]
# norms sqrt(13) each; weighted halves /sqrt(13).  Ideal
# [1.5, 1.5]/sqrt13, anti [0,0].  Alt1 weighted [1.5, 0]/sqrt13:
# d+ = d- = 1.5/sqrt13, closeness 0.5.  Alt3 weighted [1, 1]/sqrt13:
# d+ = sqrt(0.5)/sqrt13, d- = sqrt(2)/sqrt13, closeness 2/3.
src = "[closeness, info] = topsis([3 0; 0 3; 2 2], [1 1], [1 1]); "
close = val(src + "x = closeness;", "x").ravel()
assert abs(close[0] - 0.5) < 1e-12
assert abs(close[1] - 0.5) < 1e-12
assert abs(close[2] - 2 / 3) < 1e-12
ranking = val(src + "x = info.ranking;", "x").ravel()
assert ranking[0] == 3
expect_error("[c, i] = topsis([10 5; 8 3], [0.6 0.4], [1 0]);")
expect_error("[c, i] = topsis([10 0; 8 0], [0.6 0.4], [1 -1]);")
expect_error("[c, i] = topsis([10 5], [0.6 0.4], [1 -1]);")
print("phase 539 topsis: all tests passed")
