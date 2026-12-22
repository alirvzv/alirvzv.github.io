#!/usr/bin/env python3
"""Phase 822 tests: tsp3opt. Square hand case + brute-force
optimum on a seeded Euclidean instance."""
import itertools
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

# Unit square, crossing start [1 3 2 4] (both diagonals + sides):
# optimum perimeter 4.
D = ("[0 1 1.4142135623730951 1; 1 0 1 1.4142135623730951; "
     "1.4142135623730951 1 0 1; 1 1.4142135623730951 1 0]")
e = env(f"[tour,len,info]=tsp3opt({D},[1 3 2 4]);")
assert abs(e["len"][0, 0] - 4.0) < 1e-9, e["len"]
assert sorted(e["tour"].ravel().tolist()) == [1, 2, 3, 4]
assert e["tour"][0, 0] == 1

# Seeded 9-city Euclidean instance vs brute-force optimum.
rng = np.random.default_rng(7)
pts = rng.uniform(0, 10, size=(9, 2))
Dm = np.sqrt(((pts[:, None, :] - pts[None, :, :]) ** 2).sum(-1))
def mat_str(M):
    return "[" + "; ".join(
        " ".join(repr(float(v)) for v in row) for row in M) + "]"
e = env(f"[tour,len,info]=tsp3opt({mat_str(Dm)});")
optimum = min(
    sum(Dm[a, b] for a, b in zip((0,) + p, p + (0,)))
    for p in itertools.permutations(range(1, 9)))
assert e["len"][0, 0] >= optimum - 1e-9
assert abs(e["len"][0, 0] - optimum) < 1e-9, (e["len"], optimum)
tour = [int(v) - 1 for v in e["tour"].ravel()]
recomputed = sum(Dm[tour[i], tour[(i + 1) % 9]] for i in range(9))
assert abs(recomputed - e["len"][0, 0]) < 1e-9
info = e["info"].data[0][0]
assert info["initialLength"][0, 0] >= e["len"][0, 0] - 1e-12

# Collinear cities 0,1,3,6 on a line: optimum 2*6=12.
e = env("[tour,len]=tsp3opt([0 1 3 6;1 0 2 5;3 2 0 3;6 5 3 0]);")
assert abs(e["len"][0, 0] - 12.0) < 1e-9

expect_error("tsp3opt([0 1 2;2 0 1;1 2 0]);")       # asymmetric
expect_error(f"tsp3opt({D},[1 1 2 3]);")            # bad tour0
expect_error("tsp3opt([0 1;1 0]);")                 # too few
print("phase822 ok")
