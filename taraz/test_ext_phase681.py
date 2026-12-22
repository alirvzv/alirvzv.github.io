#!/usr/bin/env python3
"""Phase 681 tests: diffusion. Schedule values are hand-computed; samples match the Gaussian target moments."""
import numpy as np

from mr import run_source, EvalError


def val(src, var):
    return run_source(src).env[var]


def num(src, var="x"):
    return float(val(src, var)[0, 0])


def lit(A):
    A = np.asarray(A, dtype=float)
    if A.ndim == 1:
        A = A.reshape(-1, 1)
    rows = [" ".join(repr(float(v)) for v in row) for row in A]
    return "[" + "; ".join(rows) + "]"


def expect_error(src):
    try:
        run_source(src)
    except EvalError:
        return
    raise AssertionError(f"expected EvalError: {src}")


_cache = {}


def env_of(src):
    if src not in _cache:
        _cache[src] = run_source(src).env
    return _cache[src]


def info_val(src, name):
    return env_of(src)["info"].data[0][0][name]


def info_num(src, name):
    return float(info_val(src, name)[0, 0])


rng = np.random.default_rng(29)
X = rng.normal([2, -1], [0.5, 1.0], (128, 2))
src = (f"[samples, info] = diffusion({lit(X)}, 'Epochs', 600, "
       "'Timesteps', 50); ")
betas = info_val(src, "betas").ravel()
assert len(betas) == 50
assert abs(betas[0] - 0.0001) < 1e-12
assert abs(betas[-1] - 0.02) < 1e-12
assert np.allclose(np.diff(betas), (0.02 - 0.0001) / 49)
abar = info_val(src, "alphasCumprod").ravel()
assert abs(abar[0] - (1 - 0.0001)) < 1e-12
assert np.allclose(abar, np.cumprod(1 - betas))
assert np.all(np.diff(abar) < 0)
samples = env_of(src)["samples"]
assert samples.shape == X.shape
mean = info_val(src, "sampleMean").ravel()
assert abs(mean[0] - 2.0) < 0.5
assert abs(mean[1] + 1.0) < 0.5
std = info_val(src, "sampleStd").ravel()
assert 0.2 < std[0] < 1.0
assert 0.45 < std[1] < 1.8
hist = info_val(src, "lossHistory").ravel()
assert hist[-10:].mean() < hist[:10].mean()
expect_error(f"diffusion({lit(X)}, 'BetaStart', 0.02, "
             "'BetaEnd', 0.01);")
expect_error(f"diffusion({lit(X)}, 'Timesteps', 4);")
expect_error(f"diffusion({lit(X[:8])});")
print("phase 681 diffusion: all tests passed")
