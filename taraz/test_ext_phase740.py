#!/usr/bin/env python3
"""Phase 740 tests: emd. Two-tone separation reference."""
import numpy as np

from mr import run_source, EvalError


def expect_error(src):
    try:
        run_source(src)
    except EvalError:
        return
    raise AssertionError(f"expected EvalError: {src}")


t = np.arange(256) / 256
x = np.sin(2 * np.pi * 4 * t) + 0.5 * np.sin(2 * np.pi * 32 * t)
r = run_source("t = (0:255)/256; x = sin(2*pi*4*t) + 0.5*sin(2*pi*32*t);"
               "[imfs, residue, info] = emd(x, 5);")
imfs = r.env["imfs"]
assert imfs.shape[0] >= 2
# Exact reconstruction: modes + residue = x.
recon = imfs.sum(axis=0) + r.env["residue"].ravel()
assert np.linalg.norm(recon - x) < 1e-10
# First mode is the fast tone, second the slow tone.
assert abs(np.corrcoef(imfs[0], 0.5 * np.sin(2 * np.pi * 32 * t))[0, 1]) > 0.98
assert abs(np.corrcoef(imfs[1], np.sin(2 * np.pi * 4 * t))[0, 1]) > 0.90
info = r.env["info"].data[0][0]
assert float(info["nImf"][0, 0]) == imfs.shape[0]
# Monotonic signal: no modes, residue is the signal itself.
r = run_source("[imfs, residue, info] = emd(1:50, 5);")
assert float(r.env["info"].data[0][0]["nImf"][0, 0]) == 0
assert np.allclose(r.env["residue"].ravel(), np.arange(1, 51))
expect_error("[imfs, residue, info] = emd(ones(1, 64), 0);")
expect_error("[imfs, residue, info] = emd([1 2 3], 2);")
print("phase 740 emd: all tests passed")
