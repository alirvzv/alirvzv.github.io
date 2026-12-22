#!/usr/bin/env python3
"""Phase 424 tests: structuralts.

Seeded trend + seasonal + noise: seasonal component tracks the
truth, pattern sums to zero, trend endpoint and forecast close
to the known continuation, decomposition identity, no-seasonal
variant, error paths.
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


rng = np.random.default_rng(37)
n = 240
t = np.arange(1, n + 1, dtype=float)
trend_true = 50 + 0.15 * t
seas_true = 6 * np.sin(2 * np.pi * t / 12) \
    + 2 * np.cos(4 * np.pi * t / 12)
y = trend_true + seas_true + rng.normal(scale=0.7, size=n)
r = env(f"[comp, info] = structuralts({lit(y)}, 'Period', 12, "
        f"'Horizon', 12);")
comp = r["comp"].data[0][0]
info = r["info"].data[0][0]
seas = comp["seasonal"].ravel()
trend = comp["trend"].ravel()
assert np.corrcoef(seas, seas_true)[0, 1] > 0.95
assert np.sqrt(np.mean((seas - seas_true) ** 2)) < 1.0
assert abs(trend[-1] - trend_true[-1]) < 2.0
# Decomposition identity.
recon = trend + seas + comp["irregular"].ravel()
assert np.allclose(recon, y, atol=1e-10)
pattern = info["seasonalPattern"].ravel()
assert len(pattern) == 12
assert abs(pattern.sum()) < 1e-8
# Forecast against the known continuation.
tf = np.arange(n + 1, n + 13, dtype=float)
future = 50 + 0.15 * tf + 6 * np.sin(2 * np.pi * tf / 12) \
    + 2 * np.cos(4 * np.pi * tf / 12)
fc = info["forecast"].ravel()
assert np.sqrt(np.mean((fc - future) ** 2)) < 2.0, fc - future
assert np.all(info["forecastSE"] > 0)
sigmas = info["sigmas"].ravel()
assert sigmas[0] < 1.5                       # irregular sigma ~0.7
# Quarterly data and the level-only trend variant.
nq = 80
tq = np.arange(1, nq + 1, dtype=float)
yq = 20 + 3 * np.sin(2 * np.pi * tq / 4) \
    + rng.normal(scale=0.4, size=nq)
rq = env(f"[comp, info] = structuralts({lit(yq)}, 'Period', 4, "
         f"'Trend', 'level');")
seas_q = rq["comp"].data[0][0]["seasonal"].ravel()
assert np.corrcoef(seas_q, 3 * np.sin(2 * np.pi * tq / 4))[0, 1] \
    > 0.9
# Seasonal off: seasonal component identically zero.
rn = env(f"[comp, info] = structuralts({lit(y)}, 'Seasonal', 0);")
assert np.allclose(rn["comp"].data[0][0]["seasonal"], 0)
expect_error(f"structuralts({lit(y[:20])}, 'Period', 12);")
expect_error(f"structuralts({lit(y)}, 'Period', 1);")
expect_error(f"structuralts({lit(y)}, 'Trend', 'xx');")
expect_error("structuralts('abc');")
print("phase 424 structuralts: all tests passed")
