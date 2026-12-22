#!/usr/bin/env python3
"""Phase 275 tests: hankel/toeplitz/vander/compan. Hand values."""
import numpy as np
from scipy import linalg

from mr import run_source, EvalError


def env(src):
    return run_source(src).env


def expect_error(src):
    try:
        run_source(src)
    except EvalError:
        return
    raise AssertionError(f"expected EvalError: {src}")


# hankel([1 2 3],[3 4 5]) = [1 2 3; 2 3 4; 3 4 5]
H = env("H = hankel([1 2 3], [3 4 5]);")["H"]
assert np.array_equal(H, [[1, 2, 3], [2, 3, 4], [3, 4, 5]])
assert np.allclose(H, linalg.hankel([1, 2, 3], [3, 4, 5]))
# One-argument hankel pads r with zeros.
H = env("H = hankel([1 2 3]);")["H"]
assert np.array_equal(H, [[1, 2, 3], [2, 3, 0], [3, 0, 0]])
# Rectangular hankel.
H = env("H = hankel([1; 2], [2 3 4]);")["H"]
assert np.array_equal(H, [[1, 2, 3], [2, 3, 4]])
# toeplitz([1 2 3],[1 4 5]) = [1 4 5; 2 1 4; 3 2 1]
T = env("T = toeplitz([1 2 3], [1 4 5]);")["T"]
assert np.array_equal(T, [[1, 4, 5], [2, 1, 4], [3, 2, 1]])
assert np.allclose(T, linalg.toeplitz([1, 2, 3], [1, 4, 5]))
# One-argument toeplitz is symmetric.
T = env("T = toeplitz([1 2 3]);")["T"]
assert np.array_equal(T, [[1, 2, 3], [2, 1, 2], [3, 2, 1]])
# vander([1 2 3]) rows [1 1 1; 4 2 1; 9 3 1]; V*[1;0;0] = v.^2.
V = env("V = vander([1 2 3]);")["V"]
assert np.array_equal(V, [[1, 1, 1], [4, 2, 1], [9, 3, 1]])
# compan of (x-1)(x-2)(x-3) = x^3-6x^2+11x-6: eigenvalues 1,2,3.
C = env("C = compan([1 -6 11 -6]);")["C"]
assert np.array_equal(C, [[6, -11, 6], [1, 0, 0], [0, 1, 0]])
assert np.allclose(sorted(np.linalg.eigvals(C).real), [1, 2, 3],
                   atol=1e-9)
# Non-monic coefficients normalize.
C2 = env("C = compan([2 -12 22 -12]);")["C"]
assert np.allclose(C2, C)
expect_error("H = hankel([1 2], [9 9]);")
expect_error("T = toeplitz([1 2], [9 9]);")
expect_error("C = compan([0 1 2]);")
expect_error("V = vander([1 2; 3 4]);")
print("phase 275 structured: all tests passed")
