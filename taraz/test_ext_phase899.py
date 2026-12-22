#!/usr/bin/env python3
"""Phase 899 tests: retrybackoff.  Hand-computed caps and
geometric probabilities; delays against an independent NumPy
generator with the same seed."""
import numpy as np

from mr import run_source, EvalError


def run(src):
    env = run_source(src).env
    return env["delays"], env["info"].data[0][0]


def row(info, name):
    return [float(v) for v in info[name][0]]


def expect_error(src):
    try:
        run_source(src)
    except EvalError:
        return
    raise AssertionError(f"expected EvalError: {src}")

# Caps: min(10, 1*2^i) for i=0..4 -> 1 2 4 8 10.
delays, info = run(
    "[delays, info] = retrybackoff(1, 2, 10, 5, 7, 0.5);")
assert row(info, "caps") == [1, 2, 4, 8, 10]
assert float(info["worstCaseTotal"][0, 0]) == 25
# Delays are the seeded full-jitter draws, reproduced exactly by
# an independent generator.
expected = np.random.default_rng(7).uniform(
    0.0, np.array([1.0, 2.0, 4.0, 8.0, 10.0]))
got = [float(v) for v in delays[0]]
assert got == [float(v) for v in expected]
assert all(0 <= d <= c for d, c in zip(got, [1, 2, 4, 8, 10]))
assert abs(float(info["totalDelay"][0, 0]) - sum(got)) < 1e-12
# Success within 1 initial + 5 retries at p=0.5: 1 - 0.5^6.
assert abs(float(info["successProb"][0, 0])
           - (1 - 0.5 ** 6)) < 1e-12
# Expected retries: 0.5+0.25+0.125+0.0625+0.03125.
assert abs(float(info["expectedRetries"][0, 0]) - 0.96875) < 1e-12
reach = [0.5 ** i for i in range(1, 6)]
assert abs(float(info["expectedDelay"][0, 0])
           - sum(d * r for d, r in zip(got, reach))) < 1e-12
# Same seed, same schedule; different seed, different schedule.
delays2, _ = run("[delays, info] = retrybackoff(1, 2, 10, 5, 7, 0.5);")
assert [float(v) for v in delays2[0]] == got
delays3, _ = run("[delays, info] = retrybackoff(1, 2, 10, 5, 8, 0.5);")
assert [float(v) for v in delays3[0]] != got
# Factor 1: constant cap; failProb 0: success certain, no retries
# expected.
delays, info = run("[delays, info] = retrybackoff(3, 1, 10, 4, 0, 0);")
assert row(info, "caps") == [3, 3, 3, 3]
assert float(info["successProb"][0, 0]) == 1
assert float(info["expectedRetries"][0, 0]) == 0
expect_error("[delays, info] = retrybackoff(1, 0.5, 10, 5);")
expect_error("[delays, info] = retrybackoff(1, 2, 10, 0);")
expect_error("[delays, info] = retrybackoff(1, 2, 10, 5, 7, 1.5);")
expect_error("[delays, info] = retrybackoff(-1, 2, 10, 5);")
print("phase 899 retrybackoff: all tests passed")
