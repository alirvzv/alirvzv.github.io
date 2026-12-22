#!/usr/bin/env python3
"""Phase 297 tests: gjrgarch.

Seeded GJR-GARCH simulation with known parameters: recovery,
log-likelihood at the estimate at least the value at the truth
(recomputed here), leverage sign, variance-forecast recursion
converging to the unconditional variance, standardized residuals
with variance near 1.
"""
import numpy as np

from mr import run_source, EvalError


def val(src, var="x"):
    return np.asarray(run_source(src).env[var], dtype=float)


def num(src, var="x"):
    return float(val(src, var)[0, 0])


def lit(x):
    x = np.asarray(x, dtype=float).ravel()
    return "[" + "; ".join(repr(float(v)) for v in x) + "]"


def expect_error(src):
    try:
        run_source(src)
    except EvalError:
        return
    raise AssertionError(f"expected EvalError: {src}")


rng = np.random.default_rng(23)
omega, alpha, gamma, beta = 0.02, 0.04, 0.12, 0.88
n = 3000
e = np.zeros(n)
s2 = np.empty(n)
s2[0] = omega / (1 - alpha - gamma / 2 - beta)
e[0] = np.sqrt(s2[0]) * rng.normal()
for t in range(1, n):
    shock = alpha + (gamma if e[t - 1] < 0 else 0.0)
    s2[t] = omega + shock * e[t - 1] ** 2 + beta * s2[t - 1]
    e[t] = np.sqrt(s2[t]) * rng.normal()
src = (f"[params, loglik, info] = gjrgarch({lit(e)}, 'Mean', 0, "
       "'Horizon', 50); ")
params = val(src + "x = params;").ravel()
o_h, a_h, g_h, b_h = params
assert o_h > 0 and a_h >= 0 and g_h >= 0 and b_h >= 0
assert abs(g_h - gamma) < 0.09, params     # leverage recovered
assert abs(b_h - beta) < 0.07, params
assert abs(a_h - alpha) < 0.06, params
persist = num(src + "x = info.persistence;")
assert abs(persist - (a_h + g_h / 2 + b_h)) < 1e-10
assert persist < 1.05
# Log-likelihood beats the truth (same variance recursion).
def ll_at(pv):
    o, a_, g_, b_ = pv
    v = np.empty(n)
    v[0] = e.var()
    for t in range(1, n):
        v[t] = o + (a_ + (g_ if e[t - 1] < 0 else 0.0)) \
            * e[t - 1] ** 2 + b_ * v[t - 1]
    return -0.5 * np.sum(np.log(2 * np.pi) + np.log(v) + e**2 / v)

assert num(src + "x = loglik;") >= \
    ll_at([omega, alpha, gamma, beta]) - 1.0
# Conditional sigma series matches the recursion at the estimate.
sigma = val(src + "x = info.sigma;").ravel()
v = np.empty(n)
v[0] = e.var()
for t in range(1, n):
    v[t] = o_h + (a_h + (g_h if e[t - 1] < 0 else 0.0)) \
        * e[t - 1] ** 2 + b_h * v[t - 1]
assert np.allclose(sigma, np.sqrt(v), rtol=1e-8)
z = val(src + "x = info.stdResiduals;").ravel()
assert abs(z.var() - 1.0) < 0.08
# Forecast: recursion fc[h] = omega + persist*fc[h-1], and the
# 50-step forecast is near the unconditional variance.
fc = val(src + "x = info.forecastVar;").ravel()
assert np.allclose(fc[1:], o_h + persist * fc[:-1], rtol=1e-10)
uncond = num(src + "x = info.unconditionalVar;")
if persist < 1:
    assert abs(uncond - o_h / (1 - persist)) < 1e-10
    assert abs(fc[-1] - uncond) < 0.35 * uncond + 0.05
se = val(src + "x = info.se;").ravel()
assert np.all(np.isfinite(se)) and np.all(se > 0)

expect_error("[p, ll] = gjrgarch([0.1; -0.2; 0.05]);")   # too few
expect_error("[p, ll] = gjrgarch(ones(100, 1));")        # constant
expect_error(f"[p, ll] = gjrgarch({lit(e[:100])}, 'Horizon', 0);")
print("phase 297 gjrgarch: all tests passed")
