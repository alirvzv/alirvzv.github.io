#!/usr/bin/env python3
"""Phase 175 tests: spsolve / ilu (hand-computed)."""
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


# [4 1;1 3] x = [1;2] -> x = [1/11; 7/11]
x = val("x = spsolve(sparse([4 1; 1 3]), [1; 2]);", "x")
assert np.allclose(x, [[1 / 11], [7 / 11]]), x
# dense input, two right-hand sides: A*I = A columns
x2 = val("x = spsolve([2 0; 0 4], [2 0; 0 8]);", "x")
assert np.allclose(x2, [[1, 0], [0, 2]]), x2
# tridiagonal ILU(0) is exact: L*U == A, L unit diagonal
src = ("A = [4 1 0; 1 4 1; 0 1 4]; [L, U] = ilu(A);")
lu = val(src + "P = L * U;", "P")
assert np.allclose(lu, [[4, 1, 0], [1, 4, 1], [0, 1, 4]]), lu
L = val(src, "L")
U = val(src, "U")
assert np.allclose(np.diag(L), [1, 1, 1])
# hand value: U(2,2) = 4 - (1/4)*1 = 3.75; L(2,1) = 1/4
assert abs(U[1, 1] - 3.75) < 1e-12 and abs(L[1, 0] - 0.25) < 1e-12
# ILU as preconditioner quality on a 2-D Laplacian-like pattern:
# residual of L*U vs A only where fill was dropped
src2 = ("A = [4 -1 -1 0; -1 4 0 -1; -1 0 4 -1; 0 -1 -1 4];"
        " [L, U] = ilu(A); R = L * U - A;")
R = val(src2, "R")
assert abs(R[1, 2]) > 0 and abs(R[0, 0]) < 1e-12, R
# errors
expect_error("x = spsolve([1 2; 2 4], [1; 2]);")       # singular
expect_error("x = spsolve([1 2; 3 4], [1; 2; 3]);")    # b size
expect_error("[L, U] = ilu([0 1; 1 1]);")               # zero diagonal
expect_error("[L, U] = ilu([1 2 3; 4 5 6]);")           # not square
print("phase175 ok")
