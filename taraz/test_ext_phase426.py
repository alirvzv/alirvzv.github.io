#!/usr/bin/env python3
"""Phase 426 tests: theta.

Theta forecast with fixed alpha recomputed from the definition
(theta=0 line averaged with SES on the theta=2 line), seasonal
theta close to the known continuation, ETS selection on a
trending series, auto holdout bookkeeping, error paths.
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


rng = np.random.default_rng(43)
n = 60
t = np.arange(1, n + 1, dtype=float)
y = 20 + 0.4 * t + rng.normal(scale=1.0, size=n)
alpha = 0.3
r = env(f"[fc, info] = theta({lit(y)}, 'Method', 'theta', "
        f"'Alpha', {alpha}, 'Horizon', 5);")
# Independent recomputation from the definition.
b, a = np.polyfit(t, y, 1)
z2 = 2 * y - (a + b * t)
level = z2[0]
for v in z2:
    level = alpha * v + (1 - alpha) * level
expected = np.array([0.5 * (a + b * (n + h) + level)
                     for h in range(1, 6)])
assert np.allclose(r["fc"].ravel(), expected, atol=1e-10)
assert abs(float(r["info"].data[0][0]["slope"][0, 0]) - b) < 1e-12
# Seasonal theta against the known continuation.
n2 = 120
t2 = np.arange(1, n2 + 1, dtype=float)
y2 = (100 + 0.5 * t2) * (1 + 0.1 * np.sin(2 * np.pi * t2 / 12)) \
    + rng.normal(scale=0.8, size=n2)
r2 = env(f"[fc, info] = theta({lit(y2)}, 'Method', 'theta', "
         f"'Period', 12, 'Horizon', 12);")
tf = np.arange(n2 + 1, n2 + 13, dtype=float)
future = (100 + 0.5 * tf) * (1 + 0.1 * np.sin(2 * np.pi * tf / 12))
assert np.sqrt(np.mean((r2["fc"].ravel() - future) ** 2)) < 3.0
idx = r2["info"].data[0][0]["seasonalIndices"].ravel()
assert abs(idx.mean() - 1.0) < 1e-9 and idx.max() > 1.05
# ETS on a strongly trending series picks a trend model.
y3 = 10 + 1.2 * t + rng.normal(scale=0.7, size=n)
r3 = env(f"[fc, info] = theta({lit(y3)}, 'Method', 'ets', "
         f"'Horizon', 6);")
info3 = r3["info"].data[0][0]
assert info3["etsModel"] in ("holt", "damped"), info3["etsModel"]
future3 = 10 + 1.2 * np.arange(n + 1, n + 7, dtype=float)
assert np.sqrt(np.mean((r3["fc"].ravel() - future3) ** 2)) < 3.0
# Auto: holdout RMSEs recorded, method one of the two.
r4 = env(f"[fc, info] = theta({lit(y2)}, 'Period', 12, "
         f"'Horizon', 12);")
info4 = r4["info"].data[0][0]
assert info4["method"] in ("theta", "ets")
assert np.all(np.isfinite(info4["holdoutRmse"]))
assert np.sqrt(np.mean((r4["fc"].ravel() - future) ** 2)) < 4.0
expect_error(f"theta({lit(y[:5])});")
expect_error(f"theta({lit(y)}, 'Method', 'xx');")
expect_error(f"theta({lit(y)}, 'Alpha', 2);")
expect_error(f"theta({lit(y[:20])}, 'Period', 12);")
expect_error("theta('abc');")
print("phase 426 theta: all tests passed")
