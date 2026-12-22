#!/usr/bin/env python3
"""Phase 736 tests: robustpca. Low-rank plus sparse reference."""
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


rng = np.random.default_rng(1)
L0 = rng.standard_normal((40, 3)) @ rng.standard_normal((3, 40))
S0 = np.zeros((40, 40))
idx = rng.choice(1600, 80, replace=False)
S0.ravel()[idx] = rng.standard_normal(80) * 5
M = L0 + S0
r = run_source(f"[L, S, info] = robustpca({lit(M)});")
info = r.env["info"].data[0][0]
assert np.linalg.norm(r.env["L"] - L0) / np.linalg.norm(L0) < 0.05
assert np.linalg.norm(r.env["S"] - S0) / np.linalg.norm(S0) < 0.08
assert float(info["rank"][0, 0]) == 3
assert abs(float(info["sparsity"][0, 0]) - 0.05) < 0.02
assert float(info["relResidual"][0, 0]) < 1e-6
# Hand case: rank-1 matrix with one gross corruption.
r = run_source("u = [1;2;3;4;5]; M = u*[1 2 1 0 1]; M(2,3) = 40;"
               "[L, S, info] = robustpca(M);")
assert float(r.env["info"].data[0][0]["rank"][0, 0]) == 1
assert abs(r.env["S"][1, 2] - 38.0) < 1.0
expect_error("[L, S, info] = robustpca(zeros(4, 4));")
expect_error("[L, S, info] = robustpca(eye(4), -1);")
print("phase 736 robustpca: all tests passed")
