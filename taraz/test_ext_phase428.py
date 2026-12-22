#!/usr/bin/env python3
"""Phase 428 tests: changepoint.

Seeded piecewise-constant series: changepoints recovered;
PELT objective equals brute-force dynamic programming without
pruning (recomputed here); meanvar cost finds a variance break;
no-change series and huge penalty give no changepoints; binseg
agrees on the clear case; error paths.
"""
import numpy as np

from mr import run_source, EvalError


def env(src):
    return run_source(src).env


def lit(x):
    x = np.asarray(x, dtype=float).ravel()
    return "[" + "; ".join(repr(float(v)) for v in x) + "]"


def expect_error(src):
    try:
        run_source(src)
    except EvalError:
        return
    raise AssertionError(f"expected EvalError: {src}")


rng = np.random.default_rng(53)
y = np.concatenate([rng.normal(0, 1, 100), rng.normal(3, 1, 100),
                    rng.normal(1, 1, 100)])
r = env(f"[cps, info] = changepoint({lit(y)});")
cps = r["cps"].ravel()
assert len(cps) == 2, cps
assert abs(cps[0] - 100) <= 3 and abs(cps[1] - 200) <= 3, cps
info = r["info"].data[0][0]
assert np.allclose(info["segMeans"].ravel(), [0, 3, 1], atol=0.35)
# Objective equals unpruned DP with the same penalty.
beta = float(info["penalty"][0, 0])
n = len(y)
cs = np.concatenate([[0], np.cumsum(y)])
cs2 = np.concatenate([[0], np.cumsum(y * y)])


def cost(s, t):
    length = t - s
    return (cs2[t] - cs2[s]) - (cs[t] - cs[s]) ** 2 / length


F = np.full(n + 1, np.inf)
F[0] = -beta
for t in range(1, n + 1):
    for s in range(0, t - 1):
        if s > 0 and s < 2:
            continue
        F[t] = min(F[t], F[s] + cost(s, t) + beta)
assert abs(float(info["objective"][0, 0]) - F[n]) < 1e-8
# Variance break found by meanvar, missed-ish by mean.
yv = np.concatenate([rng.normal(0, 0.5, 150),
                     rng.normal(0, 2.5, 150)])
rv = env(f"[cps, info] = changepoint({lit(yv)}, "
         f"'Cost', 'meanvar');")
cpsv = rv["cps"].ravel()
assert len(cpsv) >= 1 and np.min(np.abs(cpsv - 150)) <= 5, cpsv
# No change: seeded white noise, BIC penalty.
yn = np.random.default_rng(2).normal(size=200)
rn = env(f"[cps, info] = changepoint({lit(yn)});")
assert rn["cps"].size == 0, rn["cps"]
# Huge penalty: nothing; tiny penalty: many.
rh = env(f"[cps, info] = changepoint({lit(y)}, 'Penalty', 1e9);")
assert rh["cps"].size == 0
rl = env(f"[cps, info] = changepoint({lit(y)}, 'Penalty', 0.5);")
assert rl["cps"].size > 5
# Binseg agrees on the clear case.
rb = env(f"[cps, info] = changepoint({lit(y)}, "
         f"'Method', 'binseg');")
cpsb = rb["cps"].ravel()
assert len(cpsb) == 2 and abs(cpsb[0] - 100) <= 3, cpsb
expect_error(f"changepoint({lit(y[:5])});")
expect_error(f"changepoint({lit(y)}, 'Cost', 'xx');")
expect_error(f"changepoint({lit(y)}, 'Penalty', -1);")
expect_error("changepoint('abc');")
print("phase 428 changepoint: all tests passed")
