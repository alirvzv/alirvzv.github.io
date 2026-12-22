#!/usr/bin/env python3
"""Phase 279 tests: symrcm / bandwidth."""
import numpy as np

from mr import run_source, EvalError


def expect_error(src):
    try:
        run_source(src)
    except EvalError:
        return
    raise AssertionError(f"expected EvalError: {src}")


# bandwidth hand values: [1 2 0; 0 1 3; 4 0 1] lower=2, upper=1.
env = run_source("[lo, up] = bandwidth([1 2 0; 0 1 3; 4 0 1]); "
                 "bw = bandwidth([1 2 0; 0 1 3; 4 0 1]);").env
assert env["lo"][0, 0] == 2 and env["up"][0, 0] == 1
assert env["bw"][0, 0] == 2
env = run_source("bw = bandwidth(eye(5));").env
assert env["bw"][0, 0] == 0
# Scrambled path graph: RCM recovers the path order, bandwidth 1.
n = 12
A = np.eye(n) + np.eye(n, k=1) + np.eye(n, k=-1)
rng0 = np.random.default_rng(5)
q0 = rng0.permutation(n)
A = A[np.ix_(q0, q0)]
lit = "[" + "; ".join(" ".join(f"{v:g}" for v in row) for row in A) + "]"
env = run_source(f"A = {lit}; p = symrcm(A); "
                 "bw0 = bandwidth(A); bw1 = bandwidth(A(p, p));").env
p = env["p"].ravel().astype(int)
assert sorted(p) == list(range(1, n + 1))
assert env["bw0"][0, 0] > 2
assert env["bw1"][0, 0] == 1
# 2-D Poisson with a scrambled ordering: RCM recovers a bandwidth
# no worse than the natural ordering (n=6 grid -> natural bw 6).
g = 6
T = 2 * np.eye(g) - np.eye(g, k=1) - np.eye(g, k=-1)
P = np.kron(np.eye(g), T) + np.kron(T, np.eye(g))
rng = np.random.default_rng(3)
q = rng.permutation(g * g)
Ps = P[np.ix_(q, q)]
lit = "[" + "; ".join(" ".join(f"{v:g}" for v in row) for row in Ps) + "]"
env = run_source(f"A = {lit}; p = symrcm(A); "
                 "bw1 = bandwidth(A(p, p));").env
assert env["bw1"][0, 0] <= g
expect_error("p = symrcm([1 2 3; 4 5 6]);")
expect_error("[lo, up] = bandwidth([1 2], [3 4]);")
print("phase 279 symrcm: all tests passed")
