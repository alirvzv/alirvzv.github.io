#!/usr/bin/env python3
"""Phase 411 tests: smc. Gaussian-Gaussian analytic posterior."""
import math

import numpy as np

from mr import run_source, EvalError


def val(src, var):
    return run_source(src).env[var]


def expect_error(src):
    try:
        run_source(src)
    except EvalError:
        return
    raise AssertionError(f"expected EvalError: {src}")


# Prior theta ~ N(0,1); one observation y=3 with sd 0.5.
# Posterior: precision 1 + 4 = 5, mean (0 + 4*3)/5 = 2.4, var 0.2.
# Evidence: y ~ N(0, 1.25), log p(3) = -0.5 log(2 pi 1.25) - 9/2.5.
log_ev_ref = -0.5 * math.log(2 * math.pi * 1.25) - 9 / 2.5
src = ("rng(3); p0 = randn(1000, 1); "
       "[p, w, logEv, info] = smc("
       "@(t) -0.5*t(1)^2 - 0.9189385332046727, "
       "@(t) -0.5*(3-t(1))^2/0.25 - 0.2257913526447274, p0, 42); ")
p = val(src + "x = p;", "x").ravel()
w = val(src + "x = w;", "x").ravel()
assert len(p) == 1000 and abs(w.sum() - 1.0) < 1e-12
mean = float(w @ p)
var = float(w @ (p - mean) ** 2)
assert abs(mean - 2.4) < 0.08
assert abs(var - 0.2) < 0.05
log_ev = float(val(src + "x = logEv;", "x")[0, 0])
assert abs(log_ev - log_ev_ref) < 0.15
beta_path = val(src + "x = info.betaPath;", "x").ravel()
assert beta_path[0] == 0.0 and beta_path[-1] == 1.0
assert np.all(np.diff(beta_path) > 0)
assert float(val(src + "x = info.nSteps;", "x")[0, 0]) >= 1
expect_error("[p, w] = smc(3, @(t) -t(1)^2, randn(100,1));")
expect_error("[p, w] = smc(@(t) -t(1)^2, @(t) -t(1)^2, randn(10,1));")
print("phase 411 smc: all tests passed")
