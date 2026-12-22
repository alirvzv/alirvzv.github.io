#!/usr/bin/env python3
"""Phase 217 tests: kstest and kstest2."""
import numpy as np
from scipy.special import ndtr

from mr import run_source, EvalError


def expect_error(src):
    try:
        run_source(src)
    except EvalError:
        return
    raise AssertionError(f"expected EvalError: {src}")


# Uniform(0,1) by hand: D = 2/3 - 0.4 = 4/15.
it = run_source("[h, p, d, cv] = kstest([0.1; 0.4; 0.9], "
                "'CDF', 'unif', 0, 1);")
assert abs(it.env["d"][0, 0] - 4 / 15) < 1e-12
assert bool(it.env["h"][0, 0]) is False
assert 0 < it.env["p"][0, 0] <= 1
assert it.env["cv"][0, 0] > it.env["d"][0, 0]

# Standard normal, symmetric sample: D = 1/3 - Phi(-1).
it = run_source("[h, p, d] = kstest([-1; 0; 1]);")
assert abs(it.env["d"][0, 0] - (1 / 3 - ndtr(-1))) < 1e-12

# Sample far in the tail: reject.
it = run_source("[h, p, d] = kstest([10; 11; 12; 13; 14]);")
assert it.env["d"][0, 0] > 0.99
assert bool(it.env["h"][0, 0]) is True
assert it.env["p"][0, 0] < 0.05

# CDF as a table: F(0.5) = 0.5 by interpolation, D = 0.5.
it = run_source("[h, p, d] = kstest(0.5, 'CDF', [0 0; 1 1]);")
assert abs(it.env["d"][0, 0] - 0.5) < 1e-12

# Critical value shrinks as alpha grows.
it = run_source("[h1, p1, d1, cv1] = kstest([-1; 0; 1], "
                "'Alpha', 0.01); "
                "[h2, p2, d2, cv2] = kstest([-1; 0; 1], "
                "'Alpha', 0.10);")
assert it.env["cv1"][0, 0] > it.env["cv2"][0, 0]

# Exponential with mean 1 at its median ln 2: F = 0.5, n = 1, D=0.5.
it = run_source("[h, p, d] = kstest(0.6931471805599453, "
                "'CDF', 'exp', 1);")
assert abs(it.env["d"][0, 0] - 0.5) < 1e-12

# Two-sample: complete separation, D = 1, exact p = 2/20 = 0.1.
it = run_source("[h, p, d] = kstest2([1; 2; 3], [4; 5; 6]);")
assert it.env["d"][0, 0] == 1.0
assert abs(it.env["p"][0, 0] - 0.1) < 1e-12
assert bool(it.env["h"][0, 0]) is False  # 0.1 > 0.05

# One-sided larger: exact p = 1/20 = 0.05.
it = run_source("[h, p, d] = kstest2([1; 2; 3], [4; 5; 6], "
                "'Tail', 'larger');")
assert it.env["d"][0, 0] == 1.0
assert abs(it.env["p"][0, 0] - 0.05) < 1e-12

# Identical samples: D = 0, p = 1.
it = run_source("[h, p, d] = kstest2([1; 2; 3], [3; 2; 1]);")
assert it.env["d"][0, 0] == 0.0
assert it.env["p"][0, 0] == 1.0

# Overlapping samples, D by hand: ECDFs differ most at 2: 2/3-1/3.
it = run_source("[h, p, d] = kstest2([1; 2; 4], [2; 3; 5]);")
assert abs(it.env["d"][0, 0] - 1 / 3) < 1e-12

expect_error("[h, p] = kstest([1; 2], 'CDF', 'norm', 0, -1);")
expect_error("[h, p] = kstest([1; 2], 'CDF', 'cauchy');")
expect_error("[h, p] = kstest2([1; 2], [3; 4], 'Alpha', 2);")
expect_error("[h, p] = kstest2([1; 2], [3; 4], 'Tail', 'both');")

print("phase 217: all tests passed")
