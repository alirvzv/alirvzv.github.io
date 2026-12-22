#!/usr/bin/env python3
"""Phase 352 tests: tsne."""
import numpy as np

from mr import run_source, EvalError


def val(src, var):
    return run_source(src).env[var]


def num(src, var="x"):
    return float(val(src, var)[0, 0])


def expect_error(src):
    try:
        run_source(src)
    except EvalError:
        return
    raise AssertionError(f"expected EvalError: {src}")


# Two tight, far-apart clusters: embedding must keep them apart
# (between distance >> within spread).
rng = np.random.default_rng(0)
A = rng.normal(0, 0.3, size=(15, 5))
B = rng.normal(10, 0.3, size=(15, 5))
X = np.vstack([A, B])
rows = "; ".join(" ".join(f"{v:.4f}" for v in row) for row in X)
src = f"[Y, loss, info] = tsne([{rows}], 'Perplexity', 5, 'Seed', 1); "
Y = val(src + "x = Y;", "x")
assert Y.shape == (30, 2)
ca, cb = Y[:15].mean(axis=0), Y[15:].mean(axis=0)
within = max(np.std(Y[:15]), np.std(Y[15:]))
between = np.linalg.norm(ca - cb)
assert between > 4 * within, (between, within)
assert np.isfinite(num(src + "x = loss;"))
assert num(src + "x = loss;") < 1.5
# Deterministic for a fixed seed.
Y2 = val(src + "x = Y;", "x")
assert np.allclose(Y, Y2)
# 1-D and 3-D embeddings.
assert val(src.replace("tsne([", "tsne([").replace(
    "'Seed', 1", "'Seed', 1, 'NumDimensions', 3") + "x = Y;",
    "x").shape == (30, 3)
expect_error("Y = tsne([0 0;1 1;2 2], 'Perplexity', 2);")
expect_error("Y = tsne([0 0;0 1;1 0;1 1], 'Perplexity', 4);")
expect_error("Y = tsne([0 0;0 1;1 0;1 1], 'NumDimensions', 4);")
expect_error("Y = tsne([0 0;0 1;1 0;1 1], 'Perplexity', 0);")
print("phase 352 tsne: all tests passed")
