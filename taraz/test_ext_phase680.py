#!/usr/bin/env python3
"""Phase 680 tests: gan. Gaussian target with known mean and std."""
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
src = f"[samples, info] = gan({lit(X)}, 'Epochs', 1200); "
samples = env_of(src)["samples"]
assert samples.shape == X.shape
mean = info_val(src, "sampleMean").ravel()
assert abs(mean[0] - 2.0) < 0.45
assert abs(mean[1] + 1.0) < 0.45
std = info_val(src, "sampleStd").ravel()
assert 0.25 < std[0] < 0.9
assert 0.5 < std[1] < 1.7
dacc = info_num(src, "dAccuracy")
assert 0.3 < dacc < 0.9
# Deterministic under a fixed seed.
small = f"[samples, info] = gan({lit(X[:32])}, 'Epochs', 30, " \
        "'Seed', 5); "
assert np.array_equal(val(small, "samples"), val(small, "samples"))
expect_error(f"gan({lit(X[:10])});")
expect_error(f"gan({lit(X)}, 'Latent', 0);")
print("phase 680 gan: all tests passed")
