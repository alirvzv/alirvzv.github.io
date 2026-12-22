#!/usr/bin/env python3
"""Phase 292 tests: gevfit.

Independent references: scipy.stats.genextreme (its shape c equals
our k; verified by log-likelihood comparison), recovery of known
parameters, and the closed-form return level.
"""
import numpy as np
from scipy import stats as st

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


rng = np.random.default_rng(21)
# Frechet-type GEV: k=0.2, sigma=2, mu=10 (scipy c = -k).
x = st.genextreme.rvs(-0.2, loc=10, scale=2, size=800,
                      random_state=rng)
src = (f"[params, loglik, stats] = gevfit({lit(x)}, "
       "'ReturnPeriods', [10; 100]); ")
params = val(src + "x = params;").ravel()
k, sigma, mu = params
assert abs(k - 0.2) < 0.1, params
assert abs(sigma - 2.0) < 0.3
assert abs(mu - 10.0) < 0.3
ll = num(src + "x = loglik;")
# MLE beats the truth and matches scipy's own fit.
ll_true = np.sum(st.genextreme.logpdf(x, -0.2, loc=10, scale=2))
assert ll >= ll_true - 1e-6
c_s, loc_s, scale_s = st.genextreme.fit(x)
ll_scipy = np.sum(st.genextreme.logpdf(x, c_s, loc=loc_s,
                                       scale=scale_s))
assert ll >= ll_scipy - 0.5, (ll, ll_scipy)
assert abs(k + c_s) < 0.05  # scipy c = -k
# Return level closed form from the fitted parameters.
levels = val(src + "x = stats.returnLevels;").ravel()
for T, lev in zip([10, 100], levels):
    y = -np.log(1 - 1 / T)
    assert abs(lev - (mu + sigma / k * (y ** (-k) - 1))) < 1e-8
assert levels[1] > levels[0]
se = val(src + "x = stats.se;").ravel()
assert np.all(se > 0) and np.all(np.isfinite(se))
ci = val(src + "x = stats.ci;")
assert np.all(ci[:, 0] < params) and np.all(params < ci[:, 1])

# Gumbel data: k near 0.
xg = st.gumbel_r.rvs(loc=5, scale=1.5, size=600, random_state=rng)
srcg = f"[params, loglik, stats] = gevfit({lit(xg)}); x = params;"
pg = val(srcg).ravel()
assert abs(pg[0]) < 0.12, pg
assert abs(pg[1] - 1.5) < 0.25 and abs(pg[2] - 5) < 0.25

# Bounded tail (k<0): finite upper endpoint above the sample max.
xb = st.genextreme.rvs(0.3, loc=0, scale=1, size=600,  # k=-0.3
                       random_state=rng)
srcb = (f"[params, loglik, stats] = gevfit({lit(xb)}); ")
assert num(srcb + "x = params(1);") < 0
endpoint = num(srcb + "x = stats.upperEndpoint;")
assert np.isfinite(endpoint) and endpoint > xb.max() - 0.5

expect_error("[p, ll] = gevfit([1; 2; 3]);")          # too few
expect_error("[p, ll] = gevfit(ones(20, 1));")        # constant
expect_error(f"[p, ll] = gevfit({lit(xg)}, 'ReturnPeriods', 1);")
print("phase 292 gevfit: all tests passed")
