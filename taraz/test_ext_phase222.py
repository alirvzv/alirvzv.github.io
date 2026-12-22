#!/usr/bin/env python3
"""Phase 222 tests: deaccr / deabcc. Hand-computed."""
import numpy as np
from mr import run_source, EvalError

def env(src):
    return run_source(src).env

def expect_error(src):
    try:
        run_source(src)
    except EvalError:
        return
    raise AssertionError(f"expected EvalError: {src}")

# One input, one output. Ratios y/x = 1, 1, 1/2 -> CCR eff 1,1,1/2.
e = env("[eff,lam,si,so,info]=deaccr([1;2;2],[1;2;1]);")
assert np.allclose(e["eff"].ravel(), [1, 1, 0.5], atol=1e-8), e["eff"]
# DMU3 target input is 0.5*2 = 1 at output 1.
assert np.allclose(e["info"].data[0][0]["targetIn"].ravel(),
                   [1, 2, 1], atol=1e-8)
assert e["info"].data[0][0]["nEfficient"][0, 0] == 2
assert np.allclose(e["si"], 0, atol=1e-8)

# Ratios 1, 3/2, 1 -> CCR eff 2/3, 1, 2/3; BCC (convex hull)
# makes all three efficient: smallest, best ratio, largest output.
e = env("eff=deaccr([1;2;4],[1;3;4]);")
assert np.allclose(e["eff"].ravel(), [2/3, 1, 2/3], atol=1e-8)
e = env("[eff,lam]=deabcc([1;2;4],[1;3;4]);")
assert np.allclose(e["eff"].ravel(), [1, 1, 1], atol=1e-8), e["eff"]
assert np.allclose(e["lam"].sum(axis=1), 1, atol=1e-8)

# Weak efficiency: DMU2 uses (2,1) for output 1, DMU1 uses (1,1).
# Radial theta = 1 (second input binds) but slack 1 in input 1.
e = env("[eff,lam,si,so,info]=deaccr([1 1;2 1],[1;1]);")
assert np.allclose(e["eff"].ravel(), [1, 1], atol=1e-8)
assert np.allclose(e["si"][1], [1, 0], atol=1e-8), e["si"]
assert e["info"].data[0][0]["weak"].ravel().tolist() == [0.0, 1.0]

expect_error("deaccr([1;-2],[1;1]);")       # negative input
expect_error("deabcc([1;2],[1;1;1]);")      # row mismatch
expect_error("deaccr([0;2],[1;1]);")        # DMU with no input
print("phase222 ok")
