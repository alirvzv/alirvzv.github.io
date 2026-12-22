#!/usr/bin/env python3
"""Phase 731 tests: compressed_sensing. Exact-recovery references."""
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


rng = np.random.default_rng(7)
A = rng.standard_normal((30, 80))
x_true = np.zeros(80)
x_true[[3, 17, 41, 55, 79]] = [2.0, -1.0, 3.0, 0.5, -2.5]
y = A @ x_true
for method in ("omp", "iht"):
    r = run_source(f"[x, info] = compressed_sensing({lit(y)}, {lit(A)}, 5, '{method}');")
    assert np.linalg.norm(r.env["x"].ravel() - x_true) < 1e-8, method
    sup = r.env["info"].data[0][0]["support"].ravel()
    assert list(sup) == [4, 18, 42, 56, 80], (method, sup)
    assert float(r.env["info"].data[0][0]["relResidual"][0, 0]) < 1e-10
# Hand case: y = 3*a2 - 2*a4 exactly.
r = run_source("A = [1 0 0.2 0; 0 1 0 0.2; 0.2 0 1 0; 0 0.2 0 1];"
               "[x, info] = compressed_sensing(A*[0;3;0;-2], A, 2);")
assert np.allclose(r.env["x"].ravel(), [0, 3, 0, -2], atol=1e-10)
expect_error("[x, info] = compressed_sensing([1;2], eye(3), 1);")
expect_error("[x, info] = compressed_sensing([1;2], eye(2), 0);")
expect_error("[x, info] = compressed_sensing([1;2], eye(2), 1, 'bp');")
expect_error("[x, info] = compressed_sensing([1;2], [1 0; 0 0], 1);")
print("phase 731 compressed_sensing: all tests passed")
