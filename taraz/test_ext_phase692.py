#!/usr/bin/env python3
"""Phase 692 tests: bandit. Exact deterministic-arm counts."""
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

# Gaussian sigma 0, mu [1 100]: UCB tries each arm once, then arm 2
# forever (the exploration bonus sqrt(2 ln t) never closes a 99 gap).
src = ("[c, m, info] = bandit([1 100], 200, 'Reward', 'gaussian', "
       "'Sigma', 0, 'Seed', 1); ")
c = val(src + "x = c;", "x").ravel()
assert list(c) == [1, 199], c
m = val(src + "x = m;", "x").ravel()
assert list(m) == [1, 100]
# Expected regret: one pull of arm 1 costs exactly 99.
assert num(src + "x = info.regret;") == 99
assert num(src + "x = info.bestArm;") == 2
# Bernoulli Thompson finds the 0.9 arm.
src2 = ("[c, m, info] = bandit([0.1 0.9], 600, 'Strategy', "
        "'thompson', 'Seed', 1); ")
c2 = val(src2 + "x = c;", "x").ravel()
assert c2[1] > 500, c2
assert num(src2 + "x = info.regret;") < 80
# UCB Bernoulli regret is logarithmic: far below linear 0.8*600.
src3 = "[c, m, info] = bandit([0.1 0.9], 600, 'Seed', 1); "
assert num(src3 + "x = info.regret;") < 60
expect_error("bandit([0.1 1.5], 100);")
expect_error("bandit([0.1 0.9], 100, 'Strategy', 'greedy');")
expect_error("bandit([0.1 0.9], 0);")
print("phase 692 bandit: all tests passed")
