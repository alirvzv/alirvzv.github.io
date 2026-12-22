#!/usr/bin/env python3
"""Phase 176 tests: wavedec / waverec Haar (hand-computed)."""
import numpy as np

from mr import run_source, EvalError


def val(src, var):
    return run_source(src).env[var]


def expect_error(src):
    try:
        run_source(src)
    except EvalError:
        return
    raise AssertionError(f"expected EvalError: {src}")


# x=[1 2 3 4], level 2: A2=5, D2=-2, D1=[-1/sqrt2, -1/sqrt2]
src = "[C, L] = wavedec([1 2 3 4], 2, 'haar');"
C = val(src, "C")
L = val(src, "L")
assert np.allclose(C, [[5, -2, -1 / np.sqrt(2), -1 / np.sqrt(2)]]), C
assert np.allclose(L, [[1, 1, 2, 4]]), L
# orthonormal: energy preserved 1+4+9+16 = 30
assert abs(np.sum(C ** 2) - 30) < 1e-12
# exact reconstruction, even and odd length
x = val(src + "x = waverec(C, L, 'haar');", "x")
assert np.allclose(x, [[1, 2, 3, 4]]), x
odd = ("[C, L] = wavedec([3 1 4 1 5], 2, 'haar');"
       "x = waverec(C, L, 'haar');")
assert np.allclose(val(odd, "x"), [[3, 1, 4, 1, 5]]), val(odd, "x")
# constant signal: all detail zero, A1 = sqrt2 * c
Cc = val("[C, L] = wavedec([2 2 2 2], 1, 'haar');", "C")
assert np.allclose(Cc, [[2 * np.sqrt(2), 2 * np.sqrt(2), 0, 0]]), Cc
# errors
expect_error("[C, L] = wavedec([1 2 3 4], 3, 'haar');")
expect_error("[C, L] = wavedec([1 2 3 4], 1, 'db4');")
expect_error("x = waverec([1 2 3], [1 1 4], 'haar');")
print("phase176 ok")
