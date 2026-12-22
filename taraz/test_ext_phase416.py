#!/usr/bin/env python3
"""Phase 416 tests: adftest.

Independent OLS recomputation of the ADF t-statistic on a seeded
series, rejection for a stationary AR(1), non-rejection for a
seeded random walk, trend model on trend-stationary data, lag
selection bounds, critical-value ordering, error paths.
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


rng = np.random.default_rng(11)
n = 400
# Stationary AR(1), phi = 0.4.
y = np.zeros(n)
e = rng.normal(size=n)
for t in range(1, n):
    y[t] = 0.4 * y[t - 1] + e[t]
r = env(f"[h, p, stat, info] = adftest({lit(y)}, 'Lags', 2);")
# Independent recomputation of the same regression.
dy = np.diff(y)
dep = dy[2:]
X = np.column_stack([np.ones(len(dep)), y[2:n - 1], dy[1:n - 2],
                     dy[0:n - 3]])
beta, *_ = np.linalg.lstsq(X, dep, rcond=None)
resid = dep - X @ beta
s2 = resid @ resid / (len(dep) - 4)
se = np.sqrt(np.diag(s2 * np.linalg.inv(X.T @ X)))
assert abs(float(r["stat"][0, 0]) - beta[1] / se[1]) < 1e-9
assert abs(float(r["info"].data[0][0]["gamma"][0, 0])
           - beta[1]) < 1e-12
assert float(r["h"][0, 0]) == 1.0          # unit root rejected
assert float(r["p"][0, 0]) < 0.01
crits = r["info"].data[0][0]["critVals"].ravel()
assert np.all(np.diff(crits) > 0)          # 1% < 2.5% < 5% < 10%
assert abs(crits[2] - (-2.86154 - 2.8903 / len(dep)
                        - 4.234 / len(dep) ** 2)) < 1e-12
# Seeded random walk: not rejected at 5%.
rw = np.cumsum(np.random.default_rng(5).normal(size=n))
r2 = env(f"[h, p, stat] = adftest({lit(rw)});")
assert float(r2["h"][0, 0]) == 0.0, r2["stat"]
assert float(r2["p"][0, 0]) > 0.05
# Trend-stationary series needs the trend model to reject.
ts = 0.05 * np.arange(n) + y
r3 = env(f"[h, p] = adftest({lit(ts)}, 'Model', 'ardtrend');")
assert float(r3["h"][0, 0]) == 1.0
# AIC lag selection stays inside the Schwert bound.
r4 = env(f"[h, p, stat, info] = adftest({lit(y)}, 'Lags', 'AIC');")
lags = float(r4["info"].data[0][0]["lags"][0, 0])
assert 0 <= lags <= int(np.floor(12 * (n / 100) ** 0.25))
assert float(r4["h"][0, 0]) == 1.0
# White noise, no-constant model.
wn = np.random.default_rng(3).normal(size=200)
r5 = env(f"[h, p] = adftest({lit(wn)}, 'Model', 'ar');")
assert float(r5["h"][0, 0]) == 1.0
expect_error(f"adftest({lit(y[:10])});")
expect_error(f"adftest({lit(np.ones(50))});")
expect_error(f"adftest({lit(y)}, 'Model', 'xx');")
expect_error(f"adftest({lit(y)}, 'Lags', -1);")
expect_error("adftest('abc');")
print("phase 416 adftest: all tests passed")
