#!/usr/bin/env python3
"""Phase 780 tests: garch11.

Data simulated here with a fixed seed from omega=0.05, alpha=0.08,
beta=0.88 (percent returns); estimates must land near the truth,
beat the homoskedastic Gaussian log-likelihood computed here, and
the Student-t variant must run on t innovations.
"""
import math

import numpy as np

from mr import run_source, EvalError


def simulate(n, omega, alpha, beta, seed, df=None):
    rng = np.random.default_rng(seed)
    if df is None:
        z = rng.standard_normal(n)
    else:
        z = rng.standard_t(df, n) / math.sqrt(df / (df - 2))
    y = np.empty(n)
    var = omega / (1 - alpha - beta)
    for t in range(n):
        y[t] = math.sqrt(var) * z[t]
        var = omega + alpha * y[t] ** 2 + beta * var
    return y


def run(y, dist=None):
    src = "model = garch11([" + " ".join(
        repr(float(v)) for v in y) + "]"
    if dist:
        src += f", '{dist}'"
    src += ");"
    return run_source(src).env["model"].data[0][0]


def field(model, name):
    return float(model[name][0, 0].real)


def expect_error(src):
    try:
        run_source(src)
    except EvalError:
        return
    raise AssertionError(f"expected EvalError: {src}")


y = simulate(1000, 0.05, 0.08, 0.88, seed=21)
model = run(y)
assert 0.02 < field(model, "alpha") < 0.18, field(model, "alpha")
assert 0.70 < field(model, "beta") < 0.97, field(model, "beta")
assert 0.85 < field(model, "persistence") < 0.999
assert field(model, "omega") > 0
assert field(model, "halfLife") > 0
# Beats homoskedastic Gaussian log-likelihood.
var_hat = np.var(y, ddof=1)
ll_homo = -0.5 * len(y) * (math.log(2 * math.pi * var_hat) + 1)
assert field(model, "logLikelihood") > ll_homo + 20
# Unconditional variance near the sample variance (truth 1.25).
assert 0.7 < field(model, "unconditionalVar") < 2.2
assert field(model, "forecastVar") > 0
std_resid = np.asarray(model["stdResiduals"], dtype=float).ravel()
assert len(std_resid) == 1000
assert abs(std_resid.var(ddof=1) - 1.0) < 0.15
# Student-t innovations: df estimate finite and in a sane range.
y_t = simulate(1000, 0.05, 0.08, 0.88, seed=33, df=6)
model_t = run(y_t, "t")
assert 2.1 < field(model_t, "df") < 30, field(model_t, "df")
assert 0.8 < field(model_t, "persistence") < 0.999
expect_error("model = garch11([0.1 -0.2 0.3]);")
expect_error("model = garch11(ones(1, 100));")
y_src = "[" + " ".join(repr(float(v)) for v in y[:60]) + "]"
expect_error(f"model = garch11({y_src}, 'cauchy');")
print("phase 780 garch11: all tests passed")
