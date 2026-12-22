#!/usr/bin/env python3
"""Phase 897 tests: tokenbucket.  Hand-traced token levels."""
import math

from mr import run_source, EvalError


def run(src):
    env = run_source(src).env
    return env["allowed"], env["info"].data[0][0]


def row(info, name):
    return [float(v) for v in info[name][0]]


def expect_error(src):
    try:
        run_source(src)
    except EvalError:
        return
    raise AssertionError(f"expected EvalError: {src}")

# Capacity 5, rate 1: burst of five at t=0 drains the bucket,
# the sixth is rejected with wait 1, two more pass at t=2.
allowed, info = run(
    "[allowed, info] = tokenbucket(5, 1, [0 0 0 0 0 0 2 2]);")
assert [float(v) for v in allowed[0]] == [1, 1, 1, 1, 1, 0, 1, 1]
assert row(info, "tokensAfter") == [4, 3, 2, 1, 0, 0, 1, 0]
assert row(info, "waitTimes") == [0, 0, 0, 0, 0, 1, 0, 0]
assert float(info["accepted"][0, 0]) == 7
assert float(info["rejected"][0, 0]) == 1
# Costs: cap 10 rate 2; t=0 pay 6 -> 4; t=1 refill to 6, pay 6
# -> 0; t=3 refill to 4 < 6, reject with wait (6-4)/2 = 1.
allowed, info = run(
    "[allowed, info] = tokenbucket(10, 2, [0 1 3], [6 6 6]);")
assert [float(v) for v in allowed[0]] == [1, 1, 0]
assert row(info, "tokensAfter") == [4, 0, 4]
assert row(info, "waitTimes") == [0, 0, 1]
# Refill is capped at capacity even after a long idle gap.
allowed, info = run("[allowed, info] = tokenbucket(3, 10, [0 100]);")
assert [float(v) for v in allowed[0]] == [1, 1]
assert row(info, "tokensAfter") == [2, 2]
# Cost above capacity can never pass; zero rate never refills.
allowed, info = run(
    "[allowed, info] = tokenbucket(2, 1, [0], [3]);")
assert [float(v) for v in allowed[0]] == [0]
assert math.isinf(row(info, "waitTimes")[0])
allowed, info = run("[allowed, info] = tokenbucket(1, 0, [0 5]);")
assert [float(v) for v in allowed[0]] == [1, 0]
assert math.isinf(row(info, "waitTimes")[1])
expect_error("[allowed, info] = tokenbucket(5, 1, [2 1]);")
expect_error("[allowed, info] = tokenbucket(0, 1, [0]);")
expect_error("[allowed, info] = tokenbucket(5, 1, [0 1], [1]);")
expect_error("[allowed, info] = tokenbucket(5, -1, [0]);")
print("phase 897 tokenbucket: all tests passed")
