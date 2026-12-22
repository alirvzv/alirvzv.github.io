#!/usr/bin/env python3
"""Phase 733 tests: dictionarylearn. Synthetic dictionary recovery."""
import numpy as np

from mr import run_source, EvalError


def lit(M):
    M = np.atleast_2d(np.asarray(M, dtype=float))
    return "[" + "; ".join(" ".join(format(float(v), '.6g') for v in row)
                            for row in M) + "]"


def expect_error(src):
    try:
        run_source(src)
    except EvalError:
        return
    raise AssertionError(f"expected EvalError: {src}")


rng = np.random.default_rng(11)
D0 = rng.standard_normal((32, 24))
D0 /= np.linalg.norm(D0, axis=0)
X0 = np.zeros((24, 400))
for j in range(400):
    idx = rng.choice(24, 2, replace=False)
    X0[idx, j] = rng.standard_normal(2)
Y = D0 @ X0
r = run_source(f"[D, X, info] = dictionarylearn({lit(Y)}, 24, 2, 30);")
info = r.env["info"].data[0][0]
hist = info["errorHistory"].ravel()
assert hist[-1] < hist[0]
assert hist[-1] < 0.05, hist[-1]
assert np.allclose(np.linalg.norm(r.env["D"], axis=0), 1.0, atol=1e-10)
assert np.max(np.sum(r.env["X"] != 0, axis=0)) <= 2
# Learned atoms match true atoms up to sign/permutation (most of them).
match = np.max(np.abs(r.env["D"].T @ D0), axis=0)
assert np.mean(match > 0.95) >= 0.75, match
expect_error("[D, X, info] = dictionarylearn(eye(3), 5, 1);")
expect_error("[D, X, info] = dictionarylearn(eye(4), 2, 3);")
print("phase 733 dictionarylearn: all tests passed")
