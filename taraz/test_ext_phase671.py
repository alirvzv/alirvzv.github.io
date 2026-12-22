#!/usr/bin/env python3
"""Phase 671 tests: cnn. Vertical vs horizontal bars; labels known by construction."""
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


rng = np.random.default_rng(7)
X, y = [], []
for i in range(24):
    img = rng.normal(0, 0.05, (6, 6))
    if i % 2 == 0:
        img[:, 1 + (i // 2) % 4] += 1
        y.append(1)
    else:
        img[1 + (i // 2) % 4, :] += 1
        y.append(2)
    X.append(img.ravel())
X = np.array(X)
y = np.array(y)
src = (f"[pred, prob, info] = cnn({lit(X)}, {lit(y)}, "
       "'ImageSize', [6 6], 'Filters', 8, 'Epochs', 250); ")
assert info_num(src, "accuracy") >= 0.95
prob = env_of(src)["prob"]
assert prob.shape == (24, 2)
assert np.allclose(prob.sum(axis=1), 1.0, atol=1e-9)
assert set(np.unique(env_of(src)["pred"])) <= {1.0, 2.0}
hist = info_val(src, "lossHistory").ravel()
assert hist[-1] < hist[0]
assert info_val(src, "filters").shape == (8, 9)
assert np.array_equal(info_val(src, "featureSize"),
                      np.array([[4.0, 4.0]]))
# Same seed, same result bit for bit.
small = (f"[pred, prob, info] = cnn({lit(X[:8])}, {lit(y[:8])}, "
         "'ImageSize', [6 6], 'Epochs', 20, 'Seed', 3); ")
assert np.array_equal(val(small, "prob"), val(small, "prob"))
expect_error(f"cnn({lit(X)}, {lit(y)}, 'ImageSize', [6 6], "
             "'KernelSize', 7);")
expect_error(f"cnn({lit(X)}, {lit(y[:10])}, 'ImageSize', [6 6]);")
expect_error(f"cnn({lit(X)}, {lit(y)}, 'ImageSize', [5 5]);")
expect_error(f"cnn({lit(X)}, {lit(y)}, 'ImageSize', [6 6], "
             "'Bogus', 1);")
print("phase 671 cnn: all tests passed")
