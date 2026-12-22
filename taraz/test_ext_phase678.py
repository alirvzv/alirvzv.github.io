#!/usr/bin/env python3
"""Phase 678 tests: autoencoder. Rank-2 data through a 2-wide bottleneck must reconstruct almost exactly."""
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


rng = np.random.default_rng(19)
A = rng.normal(size=(40, 2))
B = rng.normal(size=(2, 6))
X = A @ B
src = (f"[recon, info] = autoencoder({lit(X)}, 'Latent', 2, "
       "'Hidden', 16, 'Epochs', 600); ")
recon = env_of(src)["recon"]
assert recon.shape == X.shape
assert info_num(src, "rmse") < 0.35 * X.std()
assert info_val(src, "latent").shape == (40, 2)
assert info_num(src, "compressionRatio") == 3
hist = info_val(src, "lossHistory").ravel()
assert hist[-1] < 0.2 * hist[0]
expect_error(f"autoencoder({lit(X)}, 'Latent', 7);")
expect_error("autoencoder([1 2; 3 4]);")
expect_error(f"autoencoder({lit(X)}, 'Latent', 0);")
print("phase 678 autoencoder: all tests passed")
