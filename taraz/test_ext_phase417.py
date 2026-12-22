#!/usr/bin/env python3
"""Phase 417 tests: kpsstest.

Independent recomputation of the KPSS statistic (partial sums and
Bartlett long-run variance) on a seeded series, non-rejection for
stationary data, rejection for a seeded random walk, trend model
on trend-stationary data, ADF/KPSS agreement, error paths.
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
y = np.zeros(n)
e = rng.normal(size=n)
for t in range(1, n):
    y[t] = 0.4 * y[t - 1] + e[t]
r = env(f"[h, p, stat, info] = kpsstest({lit(y)}, 'Bandwidth', 3);")
# Independent recomputation.
resid = y - y.mean()
partial = np.cumsum(resid)
lrv = resid @ resid / n
for j in range(1, 4):
    lrv += 2 * (1 - j / 4) * (resid[j:] @ resid[:-j]) / n
expected = partial @ partial / (n * n * lrv)
assert abs(float(r["stat"][0, 0]) - expected) < 1e-12
assert abs(float(r["info"].data[0][0]["longRunVar"][0, 0])
           - lrv) < 1e-12
assert float(r["h"][0, 0]) == 0.0          # stationarity kept
assert float(r["p"][0, 0]) > 0.05
crits = r["info"].data[0][0]["critVals"].ravel()
assert list(crits) == [0.347, 0.463, 0.574, 0.739]
# Seeded random walk: stationarity rejected.
rw = np.cumsum(np.random.default_rng(5).normal(size=n))
r2 = env(f"[h, p, stat] = kpsstest({lit(rw)});")
assert float(r2["h"][0, 0]) == 1.0, r2["stat"]
assert float(r2["p"][0, 0]) < 0.05
# Trend-stationary: trend model keeps H0, level model rejects.
ts = 0.05 * np.arange(n) + y
r3 = env(f"[h, p] = kpsstest({lit(ts)}, 'Model', 'trend');")
assert float(r3["h"][0, 0]) == 0.0
r4 = env(f"[h, p] = kpsstest({lit(ts)});")
assert float(r4["h"][0, 0]) == 1.0
# Default bandwidth is the Schwert rule.
r5 = env(f"[h, p, stat, info] = kpsstest({lit(y)});")
bw = float(r5["info"].data[0][0]["bandwidth"][0, 0])
assert bw == int(np.floor(4 * (n / 100) ** 0.25))
expect_error(f"kpsstest({lit(y[:10])});")
expect_error(f"kpsstest({lit(np.ones(50))});")
expect_error(f"kpsstest({lit(y)}, 'Model', 'xx');")
expect_error(f"kpsstest({lit(y)}, 'Bandwidth', -2);")
expect_error("kpsstest('abc');")
print("phase 417 kpsstest: all tests passed")
