#!/usr/bin/env python3
"""Phase 777 tests: varcvar (four VaR/CVaR methods).

References computed here independently: historical quantile by
sorting, normal/Cornish-Fisher/Student-t formulas via scipy, on a
fixed hand-written return series; a fat-tailed series must give
Student-t and Cornish-Fisher VaR above the normal VaR at 99%.
"""
import math

import numpy as np
from scipy import stats

from mr import run_source, EvalError

RETURNS = [0.01, -0.02, 0.005, -0.03, 0.012, -0.008, 0.02, -0.015,
           0.004, -0.025, 0.009, -0.011, 0.017, -0.006, 0.003,
           -0.04, 0.014, -0.019, 0.007, -0.013]


def run(src):
    env = run_source(src).env
    return ([float(v) for v in env["var"][0]],
            [float(v) for v in env["cvar"][0]],
            env["info"].data[0][0])


def field(info, name):
    return float(info[name][0, 0].real)


def expect_error(src):
    try:
        run_source(src)
    except EvalError:
        return
    raise AssertionError(f"expected EvalError: {src}")


src_vec = "[" + " ".join(map(str, RETURNS)) + "]"
var, cvar, info = run(
    f"[var, cvar, info] = varcvar({src_vec}, 0.95);")
losses = -np.array(RETURNS)
mu, sigma = losses.mean(), losses.std(ddof=1)
hist = float(np.quantile(losses, 0.95, method="linear"))
assert abs(var[0] - hist) < 1e-14
assert abs(cvar[0] - losses[losses >= hist].mean()) < 1e-14
z = stats.norm.ppf(0.95)
assert abs(var[1] - (mu + sigma * z)) < 1e-12
assert abs(cvar[1] - (mu + sigma * stats.norm.pdf(z) / 0.05)) < 1e-12
# Moments in info match the sample moments of the losses.
centred = losses - mu
m2 = (centred ** 2).mean()
skew = (centred ** 3).mean() / m2 ** 1.5
exkurt = (centred ** 4).mean() / m2 ** 2 - 3
assert abs(field(info, "skewness") - skew) < 1e-12
assert abs(field(info, "excessKurtosis") - exkurt) < 1e-12
# Cornish-Fisher quantile from the defining expansion.
cf = mu + sigma * (z + (z ** 2 - 1) * skew / 6
                   + (z ** 3 - 3 * z) * exkurt / 24
                   - (2 * z ** 3 - 5 * z) * skew ** 2 / 36)
assert abs(var[2] - cf) < 1e-12
# Student-t with df from excess kurtosis.
df = min(4 + 6 / exkurt, 100.0) if exkurt > 0.05 else 100.0
assert abs(field(info, "studentDf") - df) < 1e-9
scale = sigma * math.sqrt((df - 2) / df)
assert abs(var[3] - (mu + scale * stats.t.ppf(0.95, df))) < 1e-12
# CVaR exceeds VaR for every method.
for v, c in zip(var, cvar):
    assert c >= v
# Fat tails: mostly tiny returns, a few crashes.  At 99% the
# heavy-tail methods must exceed the normal VaR.
rng = np.random.default_rng(11)
fat = np.concatenate([rng.normal(0, 0.005, 960),
                      rng.normal(-0.06, 0.02, 40)])
fat_src = "[" + " ".join(repr(float(v)) for v in fat) + "]"
var, cvar, info = run(
    f"[var, cvar, info] = varcvar({fat_src}, 0.99);")
assert field(info, "excessKurtosis") > 1.0
assert var[3] > var[1], var
assert var[2] > var[1], var
# Horizon scaling: deviation scales by sqrt(h).
var1, _, _ = run(f"[var, cvar, info] = varcvar({src_vec}, 0.95, 1);")
var4, _, info4 = run(
    f"[var, cvar, info] = varcvar({src_vec}, 0.95, 4);")
mu_loss = field(info4, "meanLoss")
for a, b in zip(var1, var4):
    assert abs(b - (4 * mu_loss + 2 * (a - mu_loss))) < 1e-12
expect_error("[var, cvar, info] = varcvar([0.01 -0.02 0.03], 0.95);")
expect_error(f"[var, cvar, info] = varcvar({src_vec}, 1.5);")
expect_error(f"[var, cvar, info] = varcvar({src_vec}, 0.95, 0);")
print("phase 777 varcvar: all tests passed")
