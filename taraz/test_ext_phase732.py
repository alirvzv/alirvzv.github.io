#!/usr/bin/env python3
"""Phase 732 tests: sparsecoding. Known-code references."""
import numpy as np

from mr import run_source, EvalError


def lit(M):
    M = np.atleast_2d(np.asarray(M, dtype=float))
    return "[" + "; ".join(" ".join(repr(float(v)) for v in row)
                            for row in M) + "]"


def expect_error(src):
    try:
        run_source(src)
    except EvalError:
        return
    raise AssertionError(f"expected EvalError: {src}")


rng = np.random.default_rng(3)
D = rng.standard_normal((40, 60))
X_true = np.zeros((60, 12))
for j in range(12):
    idx = rng.choice(60, 3, replace=False)
    X_true[idx, j] = rng.standard_normal(3)
Y = D @ X_true
r = run_source(f"[X, info] = sparsecoding({lit(Y)}, {lit(D)}, 3);")
assert np.linalg.norm(r.env["X"] - X_true) < 1e-8
info = r.env["info"].data[0][0]
assert float(info["relResidual"][0, 0]) < 1e-10
assert float(np.sum(info["atomUsage"])) == 36
assert float(info["meanSparsity"][0, 0]) == 3
# Early stop: one atom already explains a pure atom signal.
r = run_source(f"[X, info] = sparsecoding({lit(D[:, [5]])}, {lit(D)}, 4, 1e-9);")
assert abs(r.env["X"][5, 0] - 1.0) < 1e-10
assert np.count_nonzero(r.env["X"]) == 1
expect_error("[X, info] = sparsecoding(eye(3), eye(4), 1);")
expect_error("[X, info] = sparsecoding(eye(3), eye(3), 4);")
expect_error("[X, info] = sparsecoding(eye(3), eye(3), 1, 1.5);")
print("phase 732 sparsecoding: all tests passed")
