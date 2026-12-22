#!/usr/bin/env python3
"""Phase 682 tests: resnet. Inside/outside a circle: not linearly separable."""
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


rng = np.random.default_rng(31)
X = rng.normal(size=(80, 2))
y = ((X ** 2).sum(axis=1) < 1.0).astype(int) + 1
src = (f"[pred, prob, info] = resnet({lit(X)}, {lit(y)}, "
       "'Hidden', 24, 'Blocks', 3, 'Epochs', 400); ")
assert info_num(src, "accuracy") >= 0.9
prob = env_of(src)["prob"]
assert prob.shape == (80, 2)
assert np.allclose(prob.sum(axis=1), 1.0, atol=1e-9)
assert info_num(src, "blocks") == 3
hist = info_val(src, "lossHistory").ravel()
assert hist[-1] < hist[0]
# XOR through residual blocks.
Xx = np.array([[1, 1], [1, -1], [-1, 1], [-1, -1]] * 8,
              dtype=float)
yx = np.array([1, 2, 2, 1] * 8)
srcx = (f"[pred, prob, info] = resnet({lit(Xx)}, {lit(yx)}, "
        "'Hidden', 16, 'Blocks', 2, 'Epochs', 300); ")
assert num(srcx + "x = info.accuracy;") == 1.0
expect_error(f"resnet({lit(X)}, {lit(y)}, 'Blocks', 0);")
expect_error(f"resnet({lit(X)}, {lit(np.ones(80))});")
expect_error(f"resnet({lit(X)}, {lit(y[:9])});")
print("phase 682 resnet: all tests passed")
