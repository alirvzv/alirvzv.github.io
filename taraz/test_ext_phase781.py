#!/usr/bin/env python3
"""Phase 781 tests: englegranger cointegration.

Cointegrated pair: x a random walk, y = 2 + 1.5*x + AR(1) noise
(rho=0.5), fixed seed -- the test must reject at 5% and recover the
hedge ratio.  Two independent random walks (seed chosen so the
statistic is well above the 5% critical value) must not reject.
"""
import numpy as np

from mr import run_source, EvalError


def run(y, x):
    src = ("[stat, info] = englegranger(["
           + " ".join(repr(float(v)) for v in y) + "], ["
           + " ".join(repr(float(v)) for v in x) + "]);")
    env = run_source(src).env
    return (float(env["stat"][0, 0].real),
            env["info"].data[0][0])


def field(info, name):
    return float(info[name][0, 0].real)


def expect_error(src):
    try:
        run_source(src)
    except EvalError:
        return
    raise AssertionError(f"expected EvalError: {src}")


rng = np.random.default_rng(17)
n = 300
x = np.cumsum(rng.standard_normal(n))
noise = np.empty(n)
noise[0] = rng.standard_normal()
for t in range(1, n):
    noise[t] = 0.5 * noise[t - 1] + rng.standard_normal()
y = 2.0 + 1.5 * x + noise
stat, info = run(y, x)
assert stat < -3.34, stat
assert field(info, "cointegrated5pct") == 1.0
assert abs(field(info, "hedgeRatio") - 1.5) < 0.05
assert abs(field(info, "intercept") - 2.0) < 0.5
assert 0.2 < field(info, "halfLife") < 3.0
crit = [float(v) for v in info["criticalValues"][0]]
assert crit == [-3.90, -3.34, -3.04]
# Independent random walks: no cointegration.
rng = np.random.default_rng(23)
x2 = np.cumsum(rng.standard_normal(n))
y2 = np.cumsum(rng.standard_normal(n))
stat2, info2 = run(y2, x2)
assert stat2 > -3.34, stat2
assert field(info2, "cointegrated5pct") == 0.0
expect_error("[stat, info] = englegranger([1 2 3], [1 2 3]);")
expect_error("[stat, info] = englegranger(ones(1, 50),"
             " cumsum(ones(1, 50)));")
print("phase 781 englegranger: all tests passed")
