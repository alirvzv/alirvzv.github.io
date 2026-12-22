#!/usr/bin/env python3
"""Phase 683 tests: unet. A bright bump at a varying position; mask known by construction."""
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


rng = np.random.default_rng(37)
X, Y = [], []
for i in range(24):
    x = rng.normal(0, 0.05, 32)
    m = np.zeros(32)
    start = 2 + (i * 5) % 24
    x[start:start + 5] += 1
    m[start:start + 5] = 1
    X.append(x)
    Y.append(m)
X = np.array(X)
Y = np.array(Y)
src = (f"[prob, info] = unet({lit(X)}, {lit(Y)}, 'Channels', 8, "
       "'Epochs', 160); ")
prob = env_of(src)["prob"]
assert prob.shape == X.shape
assert np.all((prob >= 0) & (prob <= 1))
assert info_num(src, "iou") >= 0.7
assert info_num(src, "dice") >= 0.8
pred = info_val(src, "predMask")
assert set(np.unique(pred)) <= {0.0, 1.0}
# IoU recomputed independently from the returned mask.
inter = np.sum(pred * Y)
union = np.sum(np.maximum(pred, Y))
assert abs(info_num(src, "iou") - inter / union) < 1e-12
expect_error(f"unet({lit(X)}, {lit(Y * 2)});")
expect_error(f"unet({lit(X[:, :30])}, {lit(Y[:, :30])});")
expect_error(f"unet({lit(X)}, {lit(Y[:, :16])});")
print("phase 683 unet: all tests passed")
