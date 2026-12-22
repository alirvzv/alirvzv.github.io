#!/usr/bin/env python3
"""Phase 778 tests: efffrontier (analytic efficient frontier).

Hand values for mu=[0.1 0.2], Sigma=diag(0.04, 0.09): GMV weights
proportional to inverse variances [0.692307..., 0.307692...], GMV
return 0.130769..., variance 1/36.111...; tangency at rf=0 weights
proportional to Sigma^-1 mu = [2.5, 2.222...].
"""
import math

import numpy as np

from mr import run_source, EvalError


def run(src):
    env = run_source(src).env
    return (env["risk"], env["ret"], env["w"],
            env["info"].data[0][0])


def field(info, name):
    return float(info[name][0, 0].real)


def expect_error(src):
    try:
        run_source(src)
    except EvalError:
        return
    raise AssertionError(f"expected EvalError: {src}")


risk, ret, w, info = run(
    "[risk, ret, w, info] = efffrontier([0.1 0.2],"
    " [0.04 0; 0 0.09], 10, 0);")
gmv_w = [float(v) for v in info["gmvWeights"][0]]
assert abs(gmv_w[0] - 25 / 36.111111111111114) < 1e-12
assert abs(gmv_w[0] - 0.6923076923076923) < 1e-12
assert abs(gmv_w[1] - 0.3076923076923077) < 1e-12
assert abs(field(info, "gmvReturn") - 0.13076923076923078) < 1e-12
assert abs(field(info, "gmvRisk")
           - math.sqrt(1 / 36.111111111111114)) < 1e-12
tan_w = [float(v) for v in info["tangencyWeights"][0]]
assert abs(tan_w[0] - 2.5 / (2.5 + 20 / 9)) < 1e-12
assert abs(tan_w[1] - (20 / 9) / (2.5 + 20 / 9)) < 1e-12
# Frontier: weights sum to one, returns hit targets, risk minimal
# at the GMV end and increasing along the frontier.
weights = np.asarray(w, dtype=float)
assert weights.shape == (10, 2)
assert np.allclose(weights.sum(axis=1), 1.0, atol=1e-12)
mu = np.array([0.1, 0.2])
sigma = np.diag([0.04, 0.09])
rets = np.asarray(ret, dtype=float).ravel()
risks = np.asarray(risk, dtype=float).ravel()
assert np.allclose(weights @ mu, rets, atol=1e-12)
assert np.allclose(
    np.sqrt(np.einsum("ij,jk,ik->i", weights, sigma, weights)),
    risks, atol=1e-12)
assert abs(rets[0] - field(info, "gmvReturn")) < 1e-15
assert np.all(np.diff(risks) > 0)
# Tangency Sharpe beats every frontier point's Sharpe at rf=0.
assert field(info, "tangencySharpe") >= np.max(rets / risks) - 1e-12
# Correlated three-asset case: GMV variance below each asset's.
risk, ret, w, info = run(
    "[risk, ret, w, info] = efffrontier([0.08 0.12 0.15],"
    " [0.04 0.01 0.005; 0.01 0.09 0.02; 0.005 0.02 0.16], 5,"
    " 0.03);")
assert field(info, "gmvRisk") < 0.2
gmv_w = [float(v) for v in info["gmvWeights"][0]]
assert abs(sum(gmv_w) - 1.0) < 1e-12
expect_error("[risk, ret, w, info] = efffrontier([0.1], [0.04]);")
expect_error("[risk, ret, w, info] = efffrontier([0.1 0.2],"
             " [0.04 0.05; 0.05 0.04]);")
expect_error("[risk, ret, w, info] = efffrontier([0.1 0.1],"
             " [0.04 0; 0 0.09]);")
expect_error("[risk, ret, w, info] = efffrontier([0.1 0.2],"
             " [0.04 0.01; 0 0.09]);")
print("phase 778 efffrontier: all tests passed")
