#!/usr/bin/env python3
"""Phase 989 tests: bigmatstress.  Checksum, singular values
and eigenvalues recomputed independently with numpy from the
documented construction A = G + n*I, G ~ default_rng(seed)."""
import math

import numpy as np

from mr import run_source, EvalError


def run(src):
    env = run_source(src).env
    return bool(env["ok"][0, 0]), env["info"].data[0][0]


def field(info, name):
    return float(info[name][0, 0].real)


def expect_error(src):
    try:
        run_source(src)
    except EvalError:
        return
    raise AssertionError(f"expected EvalError: {src}")


ok, info = run("[ok, info] = bigmatstress(40, 42);")
assert ok
assert field(info, "n") == 40
assert field(info, "seed") == 42
rng = np.random.default_rng(42)
a = rng.standard_normal((40, 40)) + 40 * np.eye(40)
assert abs(field(info, "checksumMatmul")
           - float(np.sum(a @ a))) < 1e-6
singular = np.linalg.svd(a, compute_uv=False)
assert abs(field(info, "sigmaMax") - singular[0]) < 1e-9
assert abs(field(info, "sigmaMin") - singular[-1]) < 1e-9
assert abs(field(info, "condEst")
           - singular[0] / singular[-1]) < 1e-9
eig = np.linalg.eigvalsh(0.5 * (a + a.T))
assert abs(field(info, "eigMin") - eig[0]) < 1e-9
assert abs(field(info, "eigMax") - eig[-1]) < 1e-9
assert field(info, "residualSolve") < 1e-10
assert field(info, "matrixBytes") == 40 * 40 * 8
assert field(info, "peakTheoryBytes") == 4 * 40 * 40 * 8
assert field(info, "totalSec") >= field(info, "matmulSec")
assert all(field(info, k) >= 0 for k in
           ("matmulSec", "solveSec", "svdSec", "totalSec"))
# A different seed gives a different, still-valid stress run.
ok, info2 = run("[ok, info] = bigmatstress(30, 7);")
assert ok and field(info2, "seed") == 7
assert field(info2, "checksumMatmul") != \
    field(info, "checksumMatmul")
assert math.isfinite(field(info2, "condEst"))
assert field(info2, "condEst") >= 1
expect_error("[ok, info] = bigmatstress(9);")
expect_error("[ok, info] = bigmatstress(1201);")
expect_error("[ok, info] = bigmatstress(40.5);")
expect_error("[ok, info] = bigmatstress(40, -1);")
expect_error("[ok, info] = bigmatstress(40, 1, 2);")
print("phase 989 bigmatstress: all tests passed")
