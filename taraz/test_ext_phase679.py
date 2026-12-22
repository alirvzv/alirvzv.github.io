#!/usr/bin/env python3
"""Phase 679 tests: vae. Two clusters; KL is analytic and non-negative."""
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


rng = np.random.default_rng(23)
X = np.vstack([rng.normal([2, 2], 0.3, (25, 2)),
               rng.normal([-2, -2], 0.3, (25, 2))])
src = f"[recon, info] = vae({lit(X)}, 'Latent', 2, 'Epochs', 600); "
assert env_of(src)["recon"].shape == X.shape
assert info_num(src, "rmse") < 0.6
kl = info_num(src, "kl")
assert np.isfinite(kl) and kl >= 0
mu = info_val(src, "latentMu")
assert mu.shape == (50, 2)
# The two clusters separate in latent space.
assert np.linalg.norm(mu[:25].mean(axis=0)
                      - mu[25:].mean(axis=0)) > 1.0
assert info_val(src, "samples").shape == X.shape
lv = info_val(src, "latentLogVar")
assert np.all(np.abs(lv) <= 4.0)
expect_error(f"vae({lit(X)}, 'Beta', -1);")
expect_error(f"vae({lit(X)}, 'Latent', 0);")
expect_error("vae([1 2; 3 4; 5 6]);")
print("phase 679 vae: all tests passed")
