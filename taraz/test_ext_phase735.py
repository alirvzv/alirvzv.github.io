#!/usr/bin/env python3
"""Phase 735 tests: nmf. Exact nonnegative factor references."""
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


# Rank-1 hand case: V = [1;2;3] * [2 0 1].
r = run_source("[W, H, info] = nmf([2 0 1; 4 0 2; 6 0 3], 1, 200);")
assert float(r.env["info"].data[0][0]["relError"][0, 0]) < 1e-10
assert np.all(r.env["W"] >= 0) and np.all(r.env["H"] >= 0)
# Rank-2 random nonnegative factors.
rng = np.random.default_rng(5)
V = rng.random((12, 3)) @ rng.random((3, 9))
r = run_source(f"[W, H, info] = nmf({lit(V)}, 3, 500);")
info = r.env["info"].data[0][0]
assert float(info["relError"][0, 0]) < 1e-6, info["relError"]
assert np.linalg.norm(r.env["W"] @ r.env["H"] - V) / np.linalg.norm(V) < 1e-6
assert np.allclose(np.linalg.norm(r.env["W"], axis=0), 1.0, atol=1e-10)
hist = info["errorHistory"].ravel()
assert hist[-1] <= hist[0]
expect_error("[W, H, info] = nmf([1 -1; 2 3], 1);")
expect_error("[W, H, info] = nmf(eye(3), 4);")
print("phase 735 nmf: all tests passed")
