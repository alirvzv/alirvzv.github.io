#!/usr/bin/env python3
"""Phase 684 tests: yololike. Bright 4x4 square at known positions in a 12x12 image."""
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


rng = np.random.default_rng(41)
X, Y = [], []
for i in range(24):
    img = rng.normal(0, 0.03, (12, 12))
    r0 = 1 + (i * 3) % 7
    c0 = 1 + (i * 5) % 7
    img[r0:r0 + 4, c0:c0 + 4] += 1
    X.append(img.ravel())
    Y.append([(c0 + 2) / 12, (r0 + 2) / 12, 4 / 12, 4 / 12])
X = np.array(X)
Y = np.array(Y)
src = (f"[boxes, info] = yololike({lit(X)}, {lit(Y)}, "
       "'ImageSize', [12 12], 'Grid', 4, 'Epochs', 350); ")
boxes = env_of(src)["boxes"]
assert boxes.shape == (24, 5)
assert np.all((boxes[:, :4] > 0) & (boxes[:, :4] < 1))
assert np.all((boxes[:, 4] > 0) & (boxes[:, 4] < 1))
assert info_num(src, "meanIou") >= 0.4
# Centre error against the known ground truth.
assert np.mean(np.abs(boxes[:, :2] - Y[:, :2])) < 0.12
expect_error(f"yololike({lit(X)}, {lit(Y[:, :3])}, "
             "'ImageSize', [12 12]);")
expect_error(f"yololike({lit(X)}, {lit(Y * 2)}, "
             "'ImageSize', [12 12]);")
expect_error(f"yololike({lit(X)}, {lit(Y)}, 'ImageSize', [12 12], "
             "'Grid', 0);")
print("phase 684 yololike: all tests passed")
