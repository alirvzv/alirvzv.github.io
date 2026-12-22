#!/usr/bin/env python3
"""Phase 762 tests: qft. Hand-computed transforms."""
import math

from mr import run_source, EvalError


def val(src, var):
    return run_source(src).env[var]


def num(src, var="x"):
    return complex(val(src, var)[0, 0])


def expect_error(src):
    try:
        run_source(src)
    except EvalError:
        return
    raise AssertionError(f"expected EvalError: {src}")

# QFT|00> is the uniform superposition: every amplitude 1/2.
for k in range(1, 5):
    assert abs(num(f"y = qft([1;0;0;0]); x = y({k});") - 0.5) < 1e-12
# QFT|01> (second basis state): (1/2)[1, i, -1, -i] by
# exp(2*pi*i*j/4)/2 for j = 0..3.
expected = [0.5, 0.5j, -0.5, -0.5j]
for k, want in enumerate(expected, start=1):
    assert abs(num(f"y = qft([0;1;0;0]); x = y({k});") - want) < 1e-12
# One qubit: QFT is exactly the Hadamard matrix.
s = 1 / math.sqrt(2)
assert abs(num("y = qft([0;1]); x = y(1);") - s) < 1e-12
assert abs(num("y = qft([0;1]); x = y(2);") + s) < 1e-12
# Inverse round-trip recovers the input, phases included.
src = "x0 = [0.6; 0.8i; 0; 0]; y = qft(x0); z = qft(y, 'inverse'); "
assert abs(num(src + "x = z(1);") - 0.6) < 1e-12
assert abs(num(src + "x = z(2);") - 0.8j) < 1e-12
assert abs(num(src + "x = z(3);")) < 1e-12
# Matrix mode: U(2,2) = exp(2*pi*i/4)/2 = i/2, and U*U' = I.
assert abs(num("U = qft(2, 'matrix'); x = U(2,2);") - 0.5j) < 1e-12
assert abs(num("U = qft(2, 'matrix'); V = U*U'; x = V(3,3);")
           - 1) < 1e-12
assert abs(num("U = qft(2, 'matrix'); V = U*U'; x = V(1,4);")) < 1e-12
# Inverse matrix is the conjugate transpose: entry (2,2) = -i/2.
assert abs(num("U = qft(2, 'matrix', 'inverse'); x = U(2,2);")
           + 0.5j) < 1e-12
# Norm preservation on a non-normalised vector: |[3;4]| = 5.
assert abs(num("[y, U, info] = qft([3;4]); x = info.normOut;")
           - 5) < 1e-12
assert num("[y, U, info] = qft([1;0;0;0]); x = info.nQubits;") == 2
# Row-vector input is accepted and returned as a column.
assert abs(num("y = qft([1 0 0 0]); x = y(4);") - 0.5) < 1e-12
expect_error("y = qft([1;0;0]);")
expect_error("y = qft(2);")
expect_error("y = qft([1;0], 'sideways');")
expect_error("U = qft(11, 'matrix');")
expect_error("U = qft(0, 'matrix');")
print("phase 762 qft: all tests passed")
