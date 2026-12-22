#!/usr/bin/env python3
"""Phase 423 tests: statespace.

Seeded local-level DGP: variance recovery and smoothed state
closer to the true level than the raw observations; local-trend
on a trending series; AR(1)+noise phi recovery; forecast SE
growth; error paths.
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


rng = np.random.default_rng(29)
n = 400
mu = np.cumsum(rng.normal(scale=0.5, size=n))
y = mu + rng.normal(scale=1.0, size=n)
r = env(f"model = statespace({lit(y)}, 'Model', 'locallevel', "
        f"'Horizon', 20);")
m = r["model"].data[0][0]
sig_e = float(m["SigmaObs"][0, 0])
sig_w = float(m["SigmaState"].ravel()[0])
assert 0.7 < sig_e < 1.4, sig_e
assert 0.25 < sig_w < 0.9, sig_w
smoothed = m["Smoothed"].ravel()
assert np.mean((smoothed - mu) ** 2) < np.mean((y - mu) ** 2)
assert np.mean((smoothed - mu) ** 2) < 0.6
fc_se = m["ForecastSE"].ravel()
assert np.all(np.diff(fc_se) > 0)            # widening intervals
assert abs(m["Forecast"].ravel()[0] - smoothed[-1]) < 1.0
# Local trend recovers a deterministic slope.
t = np.arange(1, 201, dtype=float)
yt = 10 + 0.3 * t + rng.normal(scale=0.5, size=200)
r2 = env(f"model = statespace({lit(yt)}, 'Model', 'localtrend');")
m2 = r2["model"].data[0][0]
slope_end = m2["Smoothed"][-1, 1]
assert abs(slope_end - 0.3) < 0.1, slope_end
assert abs(m2["Forecast"].ravel()[0] - (10 + 0.3 * 201)) < 2.0
# AR(1) + observation noise.
x = np.zeros(n)
e = rng.normal(size=n)
for i in range(1, n):
    x[i] = 0.8 * x[i - 1] + e[i]
ya = 5 + x + rng.normal(scale=0.5, size=n)
r3 = env(f"model = statespace({lit(ya)}, 'Model', 'ar1');")
m3 = r3["model"].data[0][0]
assert abs(float(m3["Phi"][0, 0]) - 0.8) < 0.15, m3["Phi"]
assert abs(float(m3["Constant"][0, 0]) - 5) < 0.5
# Innovations roughly white: variance near InnovVar mean.
innov = m["Innovations"].ravel()[5:]
assert abs(np.var(innov)
           - np.mean(m["InnovVar"].ravel()[5:])) \
    / np.mean(m["InnovVar"].ravel()[5:]) < 0.35
expect_error(f"statespace({lit(y[:10])});")
expect_error(f"statespace({lit(y)}, 'Model', 'xx');")
expect_error(f"statespace({lit(np.ones(50))});")
expect_error("statespace('abc');")
print("phase 423 statespace: all tests passed")
