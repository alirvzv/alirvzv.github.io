#!/usr/bin/env python3
"""Phase 737 tests: tensordecomp. Constructed CP/Tucker references."""
import numpy as np

from mr import run_source, EvalError


def lit3(T):
    return "cat(3, " + ", ".join(
        "[" + "; ".join(" ".join(repr(float(v)) for v in row)
                         for row in T[:, :, k]) + "]"
        for k in range(T.shape[2])) + ")"


def expect_error(src):
    try:
        run_source(src)
    except EvalError:
        return
    raise AssertionError(f"expected EvalError: {src}")


rng = np.random.default_rng(9)
# Exact rank-2 CP tensor.
A, B, C = (rng.standard_normal((5, 2)), rng.standard_normal((4, 2)),
            rng.standard_normal((6, 2)))
T = np.einsum("ir,jr,kr->ijk", A, B, C)
r = run_source(f"[U1, U2, U3, core, info] = tensordecomp({lit3(T)}, 2, 'cp');")
info = r.env["info"].data[0][0]
assert float(info["relError"][0, 0]) < 1e-8, info["relError"]
w = info["weights"].ravel()
recon = np.einsum("r,ir,jr,kr->ijk", w, r.env["U1"], r.env["U2"], r.env["U3"])
assert np.linalg.norm(recon - T) / np.linalg.norm(T) < 1e-8
assert np.allclose(np.linalg.norm(r.env["U1"], axis=0), 1.0, atol=1e-10)
# Exact multilinear-rank-(2,2,2) Tucker tensor.
core0 = rng.standard_normal((2, 2, 2))
Q = [np.linalg.qr(rng.standard_normal((d, 2)))[0] for d in (4, 5, 6)]
T2 = np.einsum("abc,ia,jb,kc->ijk", core0, Q[0], Q[1], Q[2])
r = run_source(f"[U1, U2, U3, core, info] = tensordecomp({lit3(T2)}, 2, 'tucker');")
assert float(r.env["info"].data[0][0]["relError"][0, 0]) < 1e-10
recon = np.einsum("abc,ia,jb,kc->ijk", r.env["core"],
                   r.env["U1"], r.env["U2"], r.env["U3"])
assert np.linalg.norm(recon - T2) / np.linalg.norm(T2) < 1e-10
for U in (r.env["U1"], r.env["U2"], r.env["U3"]):
    assert np.allclose(U.T @ U, np.eye(2), atol=1e-10)
expect_error("[U1,U2,U3,core,info] = tensordecomp(eye(3), 1);")
expect_error(f"[U1,U2,U3,core,info] = tensordecomp({lit3(T)}, 2, 'hosvd');")
print("phase 737 tensordecomp: all tests passed")
