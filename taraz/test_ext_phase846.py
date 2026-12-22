#!/usr/bin/env python3
"""Phase 846 tests: elorating. Hand-computed Elo updates."""
import math

from mr import run_source, EvalError


def run(src, var="ratings"):
    env = run_source(src).env
    return env[var], env["info"].data[0][0]


def expect_error(src):
    try:
        run_source(src)
    except EvalError:
        return
    raise AssertionError(f"expected EvalError: {src}")


# Equal ratings, K=32, win: +16 / -16 exactly.
r, info = run("[ratings, info] = elorating([1500 1500], [1 2 1], 32);")
assert list(r[0]) == [1516.0, 1484.0]
assert info["expectedScores"][0, 0] == 0.5
assert abs(info["poolChange"][0, 0]) < 1e-12
# 1600 vs 1400: expected = 1/(1+10^-0.5) = 0.7597469266...
e = 1.0 / (1.0 + 10 ** -0.5)
r, info = run("[ratings, info] = elorating([1600 1400], [1 2 1], 32);")
assert abs(info["expectedScores"][0, 0] - e) < 1e-12
assert abs(r[0, 0] - (1600 + 32 * (1 - e))) < 1e-9
assert abs(r[0, 1] - (1400 - 32 * (1 - e))) < 1e-9
# Draw between unequal players moves the weaker up.
r, info = run("[ratings, info] = elorating([1600 1400], [1 2 0.5], 32);")
assert r[0, 0] < 1600 < r[0, 0] + 32
assert abs(r[0, 0] + r[0, 1] - 3000) < 1e-9
assert list(info["winsDrawsLosses"][:, 1]) == [1.0, 1.0]
# Home advantage 100 with equal ratings: expected as if +100.
r, info = run("[ratings, info] = elorating([1500 1500], [1 2 1], "
              "32, 100);")
assert abs(info["expectedScores"][0, 0]
           - 1.0 / (1.0 + 10 ** -0.25)) < 1e-12
# Sequential history: three matches, history has 4 rows, pool kept.
r, info = run("[ratings, info] = elorating([1500 1500 1600], "
              "[1 2 1; 3 1 0.5; 2 3 0], 32);")
hist = info["history"]
assert hist.shape == (4, 3)
assert abs(hist[-1].sum() - 4600) < 1e-9
assert list(info["gamesPlayed"][0]) == [2.0, 2.0, 2.0]
# winProb antisymmetry: P(i,j) + P(j,i) = 1, diagonal 0.5.
wp = info["winProb"]
for i in range(3):
    assert wp[i, i] == 0.5
    for j in range(3):
        assert abs(wp[i, j] + wp[j, i] - 1) < 1e-12
# Performance rating: player scoring 1.5/2 against two 1500s
# (ratings frozen approx by K tiny) has perf 1500 + 400*log10(3).
r, info = run("[ratings, info] = elorating([1500 1500 1500], "
              "[1 2 1; 1 3 0.5], 0.001);")
perf = info["performanceRating"][0, 0]
assert abs(perf - (1500 + 400 * math.log10(3))) < 1.0
# Perfect score has NaN performance rating.
r, info = run("[ratings, info] = elorating([1500 1500], [1 2 1]);")
assert math.isnan(info["performanceRating"][0, 0])
expect_error("[ratings, info] = elorating([1500 1500], [1 2 2]);")
expect_error("[ratings, info] = elorating([1500 1500], [1 1 1]);")
expect_error("[ratings, info] = elorating([1500 1500], [1 3 1]);")
expect_error("[ratings, info] = elorating([1500], [1 1 1]);")
expect_error("[ratings, info] = elorating([1500 1500], [1 2 1], -5);")
print("phase 846 elorating: all tests passed")
