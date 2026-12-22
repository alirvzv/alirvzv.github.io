#!/usr/bin/env python3
"""Phase 672 tests: rnn. Label is the sign of the sequence sum."""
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


rng = np.random.default_rng(11)
X = rng.normal(size=(40, 8))
y = (X.sum(axis=1) > 0).astype(int) + 1
src = (f"[pred, prob, info] = rnn({lit(X)}, {lit(y)}, "
       "'Hidden', 12, 'Epochs', 250); ")
assert info_num(src, "accuracy") >= 0.9
prob = env_of(src)["prob"]
assert prob.shape == (40, 2)
assert np.allclose(prob.sum(axis=1), 1.0, atol=1e-9)
assert info_val(src, "hiddenStates").shape == (40, 12)
hist = info_val(src, "lossHistory").ravel()
assert hist[-1] < hist[0]
# Two-dimensional inputs per step: label from the last vector.
X2 = rng.normal(size=(30, 10))
y2 = (X2[:, -2] + X2[:, -1] > 0).astype(int) + 1
src2 = (f"[pred, prob, info] = rnn({lit(X2)}, {lit(y2)}, "
        "'InputDim', 2, 'Hidden', 12, 'Epochs', 250); ")
assert info_num(src2, "seqLength") == 5
assert info_num(src2, "accuracy") >= 0.85
expect_error(f"rnn({lit(X)}, {lit(y)}, 'InputDim', 3);")
expect_error(f"rnn({lit(X)}, {lit(np.ones(40))});")
expect_error(f"rnn({lit(X)}, {lit(y[:5])});")
print("phase 672 rnn: all tests passed")
