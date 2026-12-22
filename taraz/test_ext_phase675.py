#!/usr/bin/env python3
"""Phase 675 tests: transformer. Order task: [1 -1] vs [-1 1] have the same mean, so position must be used."""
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


rng = np.random.default_rng(17)
X, y = [], []
for i in range(32):
    s = rng.normal(0, 0.1, 6)
    if i % 2 == 0:
        s[0] += 1
        s[1] -= 1
        y.append(1)
    else:
        s[0] -= 1
        s[1] += 1
        y.append(2)
    X.append(s)
X = np.array(X)
y = np.array(y)
src = (f"[pred, prob, info] = transformer({lit(X)}, {lit(y)}, "
       "'ModelDim', 16, 'Heads', 2, 'Epochs', 140); ")
assert info_num(src, "accuracy") >= 0.9
attn = info_val(src, "attentionWeights")
assert attn.shape == (6, 6)
assert np.allclose(attn.sum(axis=1), 1.0, atol=1e-9)
assert np.all(attn >= 0)
hist = info_val(src, "lossHistory").ravel()
assert hist[-1] < hist[0]
expect_error(f"transformer({lit(X)}, {lit(y)}, 'ModelDim', 16, "
             "'Heads', 3);")
expect_error(f"transformer({lit(X)}, {lit(y)}, 'InputDim', 4);")
expect_error(f"transformer({lit(X)}, {lit(y[:3])});")
print("phase 675 transformer: all tests passed")
