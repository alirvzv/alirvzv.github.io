#!/usr/bin/env python3
"""Phase 673 tests: lstm. Label is set by the first step only; the cue must survive 11 noise steps."""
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


rng = np.random.default_rng(13)
X = rng.normal(0, 0.3, (40, 12))
cue = rng.choice([-1.0, 1.0], 40)
X[:, 0] = cue
y = (cue > 0).astype(int) + 1
src = (f"[pred, prob, info] = lstm({lit(X)}, {lit(y)}, "
       "'Hidden', 12, 'Epochs', 250); ")
assert info_num(src, "accuracy") >= 0.9
prob = env_of(src)["prob"]
assert prob.shape == (40, 2)
assert np.allclose(prob.sum(axis=1), 1.0, atol=1e-9)
assert info_val(src, "hiddenStates").shape == (40, 12)
assert info_val(src, "cellStates").shape == (40, 12)
hist = info_val(src, "lossHistory").ravel()
assert hist[-1] < 0.5 * hist[0]
expect_error(f"lstm({lit(X)}, {lit(y)}, 'Hidden', 0);")
expect_error(f"lstm({lit(X)}, {lit(y[:7])});")
expect_error(f"lstm({lit(X)}, {lit(np.ones(40))});")
print("phase 673 lstm: all tests passed")
