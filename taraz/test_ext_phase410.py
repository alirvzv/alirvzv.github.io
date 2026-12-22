#!/usr/bin/env python3
"""Phase 410 tests: abc. Known posterior for a location model."""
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


# theta ~ U(0,5), summary = theta + 0.1*eps, observed 2.5.
# Exact posterior is approx N(2.5, 0.1^2) truncated to (0,5);
# ABC with keepFrac 0.01 widens it somewhat but centres on 2.5.
src = ("rng(7); [th, dist, info] = abc(@() 5*rand, "
       "@(t) t + 0.1*randn, 2.5, 20000, 0.01); ")
th = val(src + "x = th;", "x").ravel()
dist = val(src + "x = dist;", "x").ravel()
assert len(th) == 200
assert abs(th.mean() - 2.5) < 0.08
assert 0.05 < th.std(ddof=1) < 0.35
assert np.all(np.diff(dist) >= 0)  # kept in distance order
eps = float(val(src + "x = info.epsilon;", "x")[0, 0])
assert abs(eps - dist[-1]) < 1e-12
assert abs(float(val(src + "x = info.acceptRate;", "x")[0, 0])
           - 0.01) < 1e-12
# Vector theta and summary: theta in R^2, summary = theta + noise.
src2 = ("rng(9); [th, dist, info] = abc(@() 4*rand(2,1) - 2, "
        "@(t) t + 0.05*randn(2,1), [1; -1], 20000, 0.01); ")
th2 = val(src2 + "x = th;", "x")
assert th2.shape == (200, 2)
assert np.all(np.abs(th2.mean(axis=0) - [1, -1]) < 0.12)
expect_error("[t, d] = abc(3, @(t) t, 1, 1000);")
expect_error("[t, d] = abc(@() rand, @(t) t, [1; 2], 1000);")
expect_error("[t, d] = abc(@() rand, @(t) t, 1, 50);")
print("phase 410 abc: all tests passed")
