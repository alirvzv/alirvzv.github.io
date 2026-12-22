#!/usr/bin/env python3
"""Phase 427 tests: prophetlike.

Seeded piecewise-linear trend with a slope break plus Fourier
seasonality: component recovery, forecast against the known
continuation, slope-change sign at the break, second seasonality,
error paths.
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


rng = np.random.default_rng(47)
n = 180
t = np.arange(1, n + 1, dtype=float)
trend_true = 50 + 0.5 * t - 0.45 * np.maximum(0, t - 100)
seas_true = 6 * np.sin(2 * np.pi * t / 12) \
    + 2 * np.cos(4 * np.pi * t / 12)
y = trend_true + seas_true + rng.normal(scale=0.6, size=n)
r = env(f"[fc, info] = prophetlike({lit(y)}, 'Period', 12, "
        f"'Horizon', 12, 'Changepoints', 12, 'Lambda', 0.5);")
info = r["info"].data[0][0]
assert np.corrcoef(info["seasonal"].ravel(), seas_true)[0, 1] > 0.97
assert abs(info["trend"].ravel()[-1] - trend_true[-1]) < 2.5
# Decomposition identity.
recon = info["trend"].ravel() + info["seasonal"].ravel() \
    + info["residuals"].ravel()
assert np.allclose(recon, y, atol=1e-9)
# Ridge spreads the slope change over neighbouring knots: the
# total change recovers -0.45 and its centroid sits near t=100.
cps = info["changepoints"].ravel()
changes = info["slopeChanges"].ravel()
assert abs(changes.sum() + 0.45) < 0.15, changes.sum()
centroid = float(np.sum(cps * np.abs(changes))
                 / np.sum(np.abs(changes)))
assert abs(centroid - 100) < 35, centroid
# Forecast against the known continuation (slope 0.05 after break).
tf = np.arange(n + 1, n + 13, dtype=float)
future = 50 + 0.5 * tf - 0.45 * np.maximum(0, tf - 100) \
    + 6 * np.sin(2 * np.pi * tf / 12) \
    + 2 * np.cos(4 * np.pi * tf / 12)
assert np.sqrt(np.mean((r["fc"].ravel() - future) ** 2)) < 2.0
assert np.all(info["lower95"].ravel() <= r["fc"].ravel())
assert np.all(r["fc"].ravel() <= info["upper95"].ravel())
# No changepoints on a pure linear + seasonal series: near exact.
y2 = 10 + 0.2 * t + 3 * np.sin(2 * np.pi * t / 12)
r2 = env(f"[fc, info] = prophetlike({lit(y2)}, 'Period', 12, "
         f"'Horizon', 12, 'Changepoints', 0, 'Fourier', 1);")
future2 = 10 + 0.2 * tf + 3 * np.sin(2 * np.pi * tf / 12)
assert np.allclose(r2["fc"].ravel(), future2, atol=1e-6)
# Two seasonalities: weekly + yearly on daily-like data.
n3 = 364
t3 = np.arange(1, n3 + 1, dtype=float)
y3 = 100 + 0.05 * t3 + 4 * np.sin(2 * np.pi * t3 / 7) \
    + 8 * np.sin(2 * np.pi * t3 / 365.25) \
    + rng.normal(scale=0.5, size=n3)
r3 = env(f"[fc, info] = prophetlike({lit(y3)}, 'Period', 7, "
         f"'Fourier', 2, 'Period2', 365.25, 'Fourier2', 2, "
         f"'Horizon', 14);")
tf3 = np.arange(n3 + 1, n3 + 15, dtype=float)
future3 = 100 + 0.05 * tf3 + 4 * np.sin(2 * np.pi * tf3 / 7) \
    + 8 * np.sin(2 * np.pi * tf3 / 365.25)
assert np.sqrt(np.mean((r3["fc"].ravel() - future3) ** 2)) < 1.5
expect_error(f"prophetlike({lit(y[:10])});")
expect_error(f"prophetlike({lit(y)}, 'Period', 1);")
expect_error(f"prophetlike({lit(y)}, 'Lambda', -1);")
expect_error("prophetlike('abc');")
print("phase 427 prophetlike: all tests passed")
