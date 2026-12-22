#!/usr/bin/env python3
"""Phase 514 tests: faulttree. Hand-computed trees."""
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


# A & (B|C), p=(0.1,0.2,0.3): P=0.1*(1-0.8*0.7)=0.044.
# Cuts {A,B},{A,C}.  Birnbaum: dP/dpA=0.44, dP/dpB=0.1*0.7=0.07,
# dP/dpC=0.1*0.8=0.08.
e = env("[P, cuts, t, s] = faulttree('A & (B | C)', [0.1 0.2 0.3]);")
assert abs(float(e["P"][0, 0]) - 0.044) < 1e-12
assert np.array_equal(e["cuts"], np.array([[1, 2], [1, 3]], dtype=float))
assert np.allclose(e["t"][:, 2], [0.44, 0.07, 0.08], atol=1e-12)
# Fussell-Vesely for A: (P - 0)/P = 1 (A in every cut).
assert abs(e["t"][0, 3] - 1.0) < 1e-12
assert float(e["s"].data[0][0]["mostImportant"][0, 0]) == 1

# Majority 2-of-3, p=0.1 each: P=3*0.01*0.9+0.001=0.028, cuts are
# the three pairs.
e = env("[P, cuts] = faulttree('(A&B)|(A&C)|(B&C)', [0.1 0.1 0.1]);")
assert abs(float(e["P"][0, 0]) - 0.028) < 1e-12
assert np.array_equal(e["cuts"],
                      np.array([[1, 2], [1, 3], [2, 3]], dtype=float))

# Repeated event: A & (A|B) = A.  P=pA, single cut {A}, B irrelevant.
e = env("[P, cuts, t] = faulttree('A & (A | B)', [0.3 0.9]);")
assert abs(float(e["P"][0, 0]) - 0.3) < 1e-12
assert np.array_equal(e["cuts"], np.array([[1.0]]))
assert abs(e["t"][1, 2]) < 1e-12

# NOT: A & ~B, P=0.3*0.8=0.24, no cut sets (not coherent).
e = env("[P, cuts, t, s] = faulttree('A & ~B', [0.3 0.2]);")
assert abs(float(e["P"][0, 0]) - 0.24) < 1e-12
assert e["cuts"].size == 0
assert bool(e["s"].data[0][0]["coherent"][0, 0]) is False

# Order of first appearance fixes p: 'B & A' with p=(0.2,0.5) is
# B=0.2, A=0.5, P=0.1, cut {1,2} in that order.
e = env("[P, cuts] = faulttree('B and A', [0.2 0.5]);")
assert abs(float(e["P"][0, 0]) - 0.1) < 1e-12
assert np.array_equal(e["cuts"], np.array([[1.0, 2.0]]))

# Series of 10 at p=0.01: P=1e-20 exactly-ish, one cut of all ten.
expr = " & ".join(f"X{i}" for i in range(1, 11))
e = env(f"[P, cuts] = faulttree('{expr}', 0.01*ones(1,10));")
assert abs(float(e["P"][0, 0]) - 1e-20) < 1e-32
assert e["cuts"].shape == (1, 10)

expect_error("faulttree('A & (B', [0.1 0.2]);")
expect_error("faulttree('A & B', [0.1]);")
expect_error("faulttree('A & B', [0.1 1.5]);")
expect_error("faulttree('A $ B', [0.1 0.2]);")
print("test_ext_phase514: OK")
