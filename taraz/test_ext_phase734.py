#!/usr/bin/env python3
"""Phase 734 tests: ica. Known-source mixing reference."""
import numpy as np

from mr import run_source, EvalError


def expect_error(src):
    try:
        run_source(src)
    except EvalError:
        return
    raise AssertionError(f"expected EvalError: {src}")


t = np.arange(1000) / 1000
s1 = np.sin(2 * np.pi * 3 * t)
s2 = np.sign(np.sin(2 * np.pi * 7 * t + 0.3))
src = ("t = (0:999)/1000; s1 = sin(2*pi*3*t); "
       "s2 = sign(sin(2*pi*7*t + 0.3)); "
       "X = [2*s1 + s2; s1 - 1.5*s2]'; [S, A, info] = ica(X, 2);")
r = run_source(src)
S = r.env["S"]
for truth in (s1, s2):
    corrs = [abs(np.corrcoef(S[:, j], truth)[0, 1]) for j in range(2)]
    assert max(corrs) > 0.98, corrs
info = r.env["info"].data[0][0]
assert bool(info["converged"][0, 0]) is True
assert float(info["relResidual"][0, 0]) < 1e-10
# Reconstruction X = mean + S*A' checked independently.
X = np.column_stack([2 * s1 + s2, s1 - 1.5 * s2])
recon = info["mean"] + S @ r.env["A"].T
assert np.linalg.norm(recon - X) / np.linalg.norm(X) < 1e-10
expect_error("[S, A, info] = ica(randn(10, 3), 4);")
expect_error("[S, A, info] = ica([1 2; 3 4], 2);")
print("phase 734 ica: all tests passed")
