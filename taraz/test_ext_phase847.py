#!/usr/bin/env python3
"""Phase 847 tests: glicko2.

Reference values are Glickman's published Glicko-2 example:
1500/RD200/vol0.06 beats 1400/RD30, loses to 1550/RD100 and
1700/RD300 with tau=0.5 gives rating 1464.06, RD 151.52,
volatility 0.05999.
"""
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


r, info = run(
    "[ratings, info] = glicko2([1500 1400 1550 1700], "
    "[200 30 100 300], [0.06 0.06 0.06 0.06], "
    "[1 2 1; 1 3 0; 1 4 0], 0.5);")
assert abs(r[0, 0] - 1464.06) < 0.5, r[0, 0]
assert abs(info["ratingDeviations"][0, 0] - 151.52) < 0.5
assert abs(info["volatilities"][0, 0] - 0.05999) < 0.0005
assert list(info["gamesPlayed"][0]) == [3.0, 1.0, 1.0, 1.0]
# Conservative rating and interval are r -/+ 2*RD.
rd = info["ratingDeviations"][0, 0]
assert abs(info["conservativeRating"][0, 0] - (r[0, 0] - 2 * rd)) < 1e-9
assert abs(info["interval95"][1, 0] - (r[0, 0] + 2 * rd)) < 1e-9
# Winner over an equal opponent rises, loser falls, RD shrinks.
r, info = run("[ratings, info] = glicko2([1500 1500], [200 200], "
              "[0.06 0.06], [1 2 1]);")
assert r[0, 0] > 1500 > r[0, 1]
assert abs(r[0, 0] + r[0, 1] - 3000) < 1e-6
assert info["ratingDeviations"][0, 0] < 200
assert abs(info["ratingDeviations"][0, 0]
           - info["ratingDeviations"][0, 1]) < 1e-9
# Idle player: rating and volatility unchanged, RD grows to
# sqrt(RD^2 + (173.7178*sigma)^2).
r, info = run("[ratings, info] = glicko2([1500 1500 1600], "
              "[200 200 100], [0.06 0.06 0.05], [1 2 1]);")
assert r[0, 2] == 1600
expected_rd = math.sqrt(100 ** 2 + (173.7178 * 0.05) ** 2)
assert abs(info["ratingDeviations"][0, 2] - expected_rd) < 1e-9
assert info["volatilities"][0, 2] == 0.05
assert info["gamesPlayed"][0, 2] == 0
# A draw between equals leaves ratings at 1500.
r, info = run("[ratings, info] = glicko2([1500 1500], [200 200], "
              "[0.06 0.06], [1 2 0.5]);")
assert abs(r[0, 0] - 1500) < 1e-9 and abs(r[0, 1] - 1500) < 1e-9
# Uncertain player (high RD) moves more than a certain one.
r, info = run("[ratings, info] = glicko2([1500 1500], [350 30], "
              "[0.06 0.06], [1 2 1]);")
assert (r[0, 0] - 1500) > (1500 - r[0, 1])
expect_error("[ratings, info] = glicko2([1500 1500], [200], "
             "[0.06 0.06], [1 2 1]);")
expect_error("[ratings, info] = glicko2([1500 1500], [200 200], "
             "[0.06 0.06], [1 2 3]);")
expect_error("[ratings, info] = glicko2([1500 1500], [-1 200], "
             "[0.06 0.06], [1 2 1]);")
expect_error("[ratings, info] = glicko2([1500 1500], [200 200], "
             "[0.06 0.06], [1 2 1], 0);")
print("phase 847 glicko2: all tests passed")
