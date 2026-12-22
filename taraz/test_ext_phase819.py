#!/usr/bin/env python3
"""Phase 819 tests: tripgravity IPF. Hand-computed."""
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

# Uniform friction: T_ij = P_i*A_j/total = 50 everywhere.
e = env("[T,info]=tripgravity([100 100],[100 100],[1 1;1 1]);")
assert np.allclose(e["T"], [[50, 50], [50, 50]], atol=1e-8)

# Symmetric friction [2 1;1 2], P=A=[100 100]: by symmetry
# T=[a b;b a], a+b=100 and a/b=2 -> a=200/3, b=100/3.
e = env("[T,info]=tripgravity([100 100],[100 100],[2 1;1 2]);")
assert np.allclose(e["T"], [[200/3, 100/3], [100/3, 200/3]],
                   atol=1e-8)

# Attractions rescaled: P total 300, A=[1 1] -> scaled [150 150];
# row sums [100 200], col sums [150 150], total 300.
e = env("[T,info]=tripgravity([100 200],[1 1],[2 1;1 2]);")
assert np.allclose(np.sum(e["T"], axis=1), [100, 200], atol=1e-7)
assert np.allclose(np.sum(e["T"], axis=0), [150, 150], atol=1e-7)
info = e["info"].data[0][0]
assert abs(info["attractionScale"][0, 0] - 150.0) < 1e-9
assert abs(info["totalTrips"][0, 0] - 300.0) < 1e-7

# Forbidden pair stays zero and margins still balance.
e = env("[T,info]=tripgravity([100 100 100],[100 100 100],"
        "[1 0 1;1 1 1;1 1 1]);")
assert e["T"][0, 1] == 0.0
assert np.allclose(np.sum(e["T"], axis=1), [100, 100, 100],
                   atol=1e-7)
assert np.allclose(np.sum(e["T"], axis=0), [100, 100, 100],
                   atol=1e-7)

expect_error("tripgravity([100 100],[100 100],[1 1]);")   # F shape
expect_error("tripgravity([100 100],[100 100],[0 0;1 1]);")  # stuck
expect_error("tripgravity([-1 100],[100 100],[1 1;1 1]);")
expect_error("tripgravity([0 0],[100 100],[1 1;1 1]);")
print("phase819 ok")
