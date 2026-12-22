#!/usr/bin/env python3
"""Phase 676 tests: bertlike. Alternating ABAB / BABA: masked tokens are fixed by either neighbour."""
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


X = np.array([[1, 2] * 4 if i % 2 == 0 else [2, 1] * 4
              for i in range(16)], dtype=float)
src = (f"[filled, info] = bertlike({lit(X)}, 'MaskRate', 0.25, "
       "'Layers', 1, 'Epochs', 160); ")
assert info_num(src, "maskedAccuracy") >= 0.85
assert info_num(src, "nMasked") == 32  # 2 per row of 8
mask = info_val(src, "mask")
filled = env_of(src)["filled"]
assert mask.shape == X.shape and filled.shape == X.shape
# Unmasked positions are returned untouched.
assert np.array_equal(filled[mask == 0], X[mask == 0])
hist = info_val(src, "lossHistory").ravel()
assert hist[-1] < hist[0]
expect_error("bertlike([0 1 2; 1 2 1]);")
expect_error(f"bertlike({lit(X)}, 'Vocab', 1);")
expect_error(f"bertlike({lit(X)}, 'MaskRate', 0.95);")
expect_error(f"bertlike({lit(X)}, 'Heads', 3, 'ModelDim', 16);")
print("phase 676 bertlike: all tests passed")
