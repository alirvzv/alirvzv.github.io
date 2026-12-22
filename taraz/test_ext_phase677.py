#!/usr/bin/env python3
"""Phase 677 tests: gptlike. Period-3 token cycle; continuation is known exactly."""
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


X = np.array([[1, 2, 3, 1, 2, 3, 1, 2],
              [2, 3, 1, 2, 3, 1, 2, 3],
              [3, 1, 2, 3, 1, 2, 3, 1]] * 6, dtype=float)
src = (f"[seq, info] = gptlike({lit(X)}, 'Prompt', [1 2], "
       "'Steps', 6, 'Layers', 1, 'Epochs', 160); ")
assert np.array_equal(env_of(src)["seq"],
                      np.array([[1, 2, 3, 1, 2, 3, 1, 2]],
                               dtype=float))
assert info_num(src, "nextTokenAccuracy") >= 0.9
loss = info_num(src, "loss")
ppl = info_num(src, "perplexity")
assert abs(ppl - np.exp(loss)) < 1e-9 * max(1.0, ppl)
# Without a prompt: next-token prediction at every position.
src2 = (f"[seq, info] = gptlike({lit(X)}, 'Layers', 1, "
        "'Epochs', 60); ")
assert env_of(src2)["seq"].shape == X.shape
expect_error(f"gptlike({lit(X)}, 'Prompt', [1 9], 'Vocab', 3);")
expect_error(f"gptlike({lit(X)}, 'Steps', 0);")
expect_error("gptlike([1 0 2; 2 1 3]);")
print("phase 677 gptlike: all tests passed")
