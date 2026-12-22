#!/usr/bin/env python3
"""Phase 506 tests: lossnetwork. Hand-computed product form."""
import math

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


def erlang_b(a, c):
    # Independent recursion B(0)=1, B(n)=aB(n-1)/(n+aB(n-1)).
    b = 1.0
    for n in range(1, c + 1):
        b = a * b / (n + a * b)
    return b


# Single link, one route: Erlang B.  a=2, C=3.
e = env("[b, s, t] = lossnetwork(1, 3, 2);")
assert abs(e["b"][0, 0] - erlang_b(2, 3)) < 1e-12
# Large capacity through Kaufman-Roberts, checked by the recursion.
e = env("[b, s] = lossnetwork(1, 200, 180);")
assert abs(e["b"][0, 0] - erlang_b(180, 200)) < 1e-10

# Two routes sharing one unit, rho=(1,1): states (0,0),(1,0),(0,1)
# equiprobable, so each route blocks with probability 2/3.
e = env("[b, s, t] = lossnetwork([1 1], 1, [1 1]);")
assert np.allclose(e["b"], [[2 / 3, 2 / 3]], atol=1e-12)
assert np.allclose(t_carried := e["t"][:, 3], [1 / 3, 1 / 3], atol=1e-12)

# Independent links: blocking factorises, 1/2 and 2/3.
e = env("[b, s] = lossnetwork([1 0; 0 1], [1 1], [1 2]);")
assert np.allclose(e["b"], [[0.5, 2 / 3]], atol=1e-12)

# Bandwidth 2 on capacity 3, rho=1: n=0 or 1 equiprobable, and a
# new call needs 2 units, so blocking = P(n=1) = 1/2.
e = env("[b, s] = lossnetwork(2, 3, 1);")
assert abs(e["b"][0, 0] - 0.5) < 1e-12

# Shared bottleneck, mean carried identity mean_n = rho(1-B), and
# link utilisation = mean occupancy / C from the table.
e = env("[b, s, t] = lossnetwork([1 1; 1 0], [2 1], [1.5 0.5]);")
assert np.allclose(e["t"][:, 4], e["t"][:, 3], atol=1e-10)
util = e["s"].data[0][0]["linkUtilization"][0]
mean_occ = np.array([e["t"][0, 4] + e["t"][1, 4], e["t"][0, 4]])
assert np.allclose(util, mean_occ / [2, 1], atol=1e-10)
assert 0 < e["b"][0, 1] < e["b"][0, 0] < 1  # route 1 uses both links

expect_error("lossnetwork([1 1], [1 1], [1 1]);")   # shape mismatch
expect_error("lossnetwork([1 -1], 2, [1 1]);")
expect_error("lossnetwork([0 1], 2, [1 1]);")       # route uses nothing
expect_error("lossnetwork(1, 2, -1);")
print("test_ext_phase506: OK")
