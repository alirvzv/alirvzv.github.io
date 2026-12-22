#!/usr/bin/env python3
"""Phase 430 tests: spectralgranger.

Seeded one-directional DGP (x drives y at a lag, not conversely):
time-domain log ratios and p-values separate the directions, the
frequency average of the spectral curve matches the time-domain
value (Geweke identity), coherence in [0, 1], independent series
show near-zero causality, AIC order selection, error paths.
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


rng = np.random.default_rng(61)
n = 800
x = np.zeros(n)
y = np.zeros(n)
ex = rng.normal(size=n)
ey = rng.normal(size=n)
for t in range(2, n):
    x[t] = 0.7 * x[t - 1] + ex[t]
    y[t] = 0.5 * y[t - 1] + 0.9 * x[t - 1] + ey[t]
r = env(f"[g, info] = spectralgranger({lit(x)}, {lit(y)}, "
        f"'Order', 3);")
g = r["g"].ravel()
info = r["info"].data[0][0]
assert g[0] > 0.3, g                         # x -> y strong
assert g[1] < 0.05, g                        # y -> x absent
assert float(info["pX2Y"][0, 0]) < 0.001
assert float(info["pY2X"][0, 0]) > 0.01
# Geweke identity: frequency average equals time-domain value.
freq = info["freq"].ravel()
avg_x2y = np.trapz(info["specX2Y"].ravel(), freq) / 0.5
avg_y2x = np.trapz(info["specY2X"].ravel(), freq) / 0.5
assert abs(avg_x2y - g[0]) < 0.08, (avg_x2y, g[0])
assert abs(avg_y2x - g[1]) < 0.08, (avg_y2x, g[1])
coh = info["coherence"].ravel()
assert np.all((coh >= 0) & (coh <= 1.0 + 1e-9))
assert coh.max() > 0.3
assert np.all(info["specX2Y"] >= 0)
# Independent series: both directions near zero.
xi = np.random.default_rng(3).normal(size=n)
yi = np.random.default_rng(4).normal(size=n)
ri = env(f"[g, info] = spectralgranger({lit(xi)}, {lit(yi)}, "
         f"'Order', 2);")
assert np.all(ri["g"].ravel() < 0.05), ri["g"]
# AIC order selection runs and stays in bounds.
ra = env(f"[g, info] = spectralgranger({lit(x)}, {lit(y)}, "
         f"'Order', 'AIC');")
order = float(ra["info"].data[0][0]["order"][0, 0])
assert 1 <= order <= 10
assert ra["g"].ravel()[0] > 0.3
expect_error(f"spectralgranger({lit(x)}, {lit(y[:100])});")
expect_error(f"spectralgranger({lit(x[:30])}, {lit(y[:30])});")
expect_error(f"spectralgranger({lit(x)}, {lit(y)}, 'Order', 0);")
expect_error("spectralgranger('a', 'b');")
print("phase 430 spectralgranger: all tests passed")
