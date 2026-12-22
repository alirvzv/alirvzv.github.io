#!/usr/bin/env python3
"""Phase 511 tests: burnin.

Exponential single population: burn-in cannot change mission
reliability (memoryless) and only adds cost, so tOpt=0.  The mixture
optimum is checked against a brute-force grid of the cost formula
recomputed here.
"""
import math

import numpy as np
from mr import run_source, EvalError


def env(src):
    return run_source(src).env


def field(e, name):
    return float(e["s"].data[0][0][name][0, 0])


def expect_error(src):
    try:
        run_source(src)
    except EvalError:
        return
    raise AssertionError(f"expected EvalError: {src}")


e = env("[t, s, tb] = burnin(0, 1, 1000, [0.1 10 500], 500);")
assert float(e["t"][0, 0]) == 0.0
assert abs(field(e, "reliabilityMissionOpt")
           - math.exp(-0.5)) < 1e-12
assert abs(field(e, "saving")) < 1e-12

# Weak/main mixture from the help example.
e = env("[t, s, tb] = burnin(0.1, [0.5 2], [50 5000],"
        " [0.01 10 1000], 1000);")
t_opt = float(e["t"][0, 0])
assert t_opt > 0
assert field(e, "costOpt") < field(e, "costNoBurnin")
assert field(e, "reliabilityMissionOpt") \
    > field(e, "reliabilityMissionNoBurnin")
assert 0 < field(e, "yield") < 1


def cost(t):
    def rel(x):
        return 0.1 * math.exp(-(x / 50) ** 0.5) \
            + 0.9 * math.exp(-(x / 5000) ** 2)
    return (0.01 * t + 10 * (1 - rel(t))) / rel(t) \
        + 1000 * (1 - rel(t + 1000) / rel(t))


grid = np.concatenate(([0.0], np.geomspace(0.01, 5000, 4000)))
brute = min(cost(t) for t in grid)
assert abs(field(e, "costOpt") - brute) < 0.02 * brute
assert abs(cost(t_opt) - field(e, "costOpt")) < 1e-8
# Table cost column matches the independent formula.
for row in e["tb"][::10]:
    assert abs(row[1] - cost(row[0])) < 1e-8

# Free burn-in time and free burn-in failures: longer is better until
# the weak are screened, so tOpt is large and reliability rises.
e = env("[t, s] = burnin(0.2, [0.5 2], [20 5000], [0 0 1000], 1000);")
assert float(e["t"][0, 0]) > 100
assert field(e, "reliabilityMissionOpt") \
    > field(e, "reliabilityMissionNoBurnin") + 0.1

expect_error("burnin(1.5, [0.5 2], [50 5000], [0.01 10 1000], 1000);")
expect_error("burnin(0.1, [0.5 2], [50], [0.01 10 1000], 1000);")
expect_error("burnin(0.1, [0.5 2], [50 5000], [0.01 10], 1000);")
expect_error("burnin(0.5, 2, 5000, [0.01 10 1000], 1000);")
print("test_ext_phase511: OK")
