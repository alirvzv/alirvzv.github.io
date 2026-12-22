#!/usr/bin/env python3
"""Phase 425 tests: hwforecast (replacement for existing
holtwinters).

Exact forecast on a perfectly repeating seasonal pattern,
multiplicative seasonality selected and forecast close to the
known continuation on a growing-amplitude series, damped trend
below additive trend, fixed-parameter run, interval ordering,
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


# Perfectly repeating quarterly pattern: exact forecast.
pattern = np.array([10.0, 20.0, 30.0, 40.0])
y = np.tile(pattern, 6)
r = env(f"[fc, info] = hwforecast({lit(y)}, 4, 'Horizon', 4, "
        f"'Seasonal', 'additive', 'Trend', 'none');")
assert np.allclose(r["fc"].ravel(), pattern, atol=1e-8), r["fc"]
# Growing seasonal amplitude -> multiplicative selected.
rng = np.random.default_rng(41)
t = np.arange(1, 97, dtype=float)
level = 100 + 1.5 * t
y2 = level * (1 + 0.25 * np.sin(2 * np.pi * t / 12)) \
    + rng.normal(scale=1.0, size=len(t))
r2 = env(f"[fc, info] = hwforecast({lit(y2)}, 12, 'Horizon', 12);")
info2 = r2["info"].data[0][0]
assert info2["seasonalModel"] == "multiplicative", info2
tf = np.arange(97, 109, dtype=float)
future = (100 + 1.5 * tf) * (1 + 0.25 * np.sin(2 * np.pi * tf / 12))
fc2 = r2["fc"].ravel()
assert np.sqrt(np.mean((fc2 - future) ** 2)) < 6.0, fc2 - future
params = info2["params"].ravel()
assert np.all((params[:3] >= 0) & (params[:3] <= 1))
assert np.all(info2["lower95"] <= info2["lower80"])
assert np.all(info2["upper80"] <= info2["upper95"])
assert np.all(info2["lower80"].ravel() <= fc2)
# Additive seasonality on constant-amplitude data.
y3 = 50 + 0.4 * t + 8 * np.sin(2 * np.pi * t / 12) \
    + rng.normal(scale=0.5, size=len(t))
r3 = env(f"[fc, info] = hwforecast({lit(y3)}, 12, 'Horizon', 12, "
         f"'Seasonal', 'additive', 'Trend', 'additive');")
future3 = 50 + 0.4 * tf + 8 * np.sin(2 * np.pi * tf / 12)
assert np.sqrt(np.mean((r3["fc"].ravel() - future3) ** 2)) < 2.0
# Damped trend forecasts below additive trend on the same data.
rd = env(f"[fc, info] = hwforecast({lit(y3)}, 12, 'Horizon', 24, "
         f"'Seasonal', 'additive', 'Trend', 'damped');")
ra = env(f"[fc, info] = hwforecast({lit(y3)}, 12, 'Horizon', 24, "
         f"'Seasonal', 'additive', 'Trend', 'additive');")
assert rd["fc"].ravel()[-1] < ra["fc"].ravel()[-1]
assert 0.8 <= rd["info"].data[0][0]["params"].ravel()[3] <= 1.0
# Fixed parameters are honoured.
rf = env(f"[fc, info] = hwforecast({lit(y3)}, 12, 'Horizon', 6, "
         f"'Seasonal', 'additive', 'Trend', 'additive', "
         f"'Params', [0.5 0.1 0.2]);")
assert np.allclose(rf["info"].data[0][0]["params"].ravel()[:3],
                   [0.5, 0.1, 0.2])
expect_error(f"hwforecast({lit(y[:6])}, 4);")
expect_error(f"hwforecast({lit(y3)}, 1);")
expect_error(f"hwforecast({lit(-y3)}, 12, "
             f"'Seasonal', 'multiplicative');")
expect_error(f"hwforecast({lit(y3)}, 12, 'Params', [2 0 0]);")
expect_error("hwforecast('abc', 12);")
print("phase 425 hwforecast: all tests passed")
