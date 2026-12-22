#!/usr/bin/env python3
"""Phase 761 tests: quantumgate. Hand-computed matrices."""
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

s = 1 / math.sqrt(2)
# Hadamard entries and H*H = I, computed inside the language.
assert abs(num("U = quantumgate('H'); x = U(1,2);") - s) < 1e-12
assert abs(num("U = quantumgate('H'); V = U*U; x = V(2,2);") - 1) < 1e-12
assert abs(num("U = quantumgate('H'); V = U*U; x = V(1,2);")) < 1e-12
# Pauli algebra: X*Y = i*Z, so (X*Y)(1,1) = i and (2,2) = -i.
assert abs(num("V = quantumgate('X')*quantumgate('Y'); x = V(1,1);")
           - 1j) < 1e-12
assert abs(num("V = quantumgate('X')*quantumgate('Y'); x = V(2,2);")
           + 1j) < 1e-12
# Rx(pi) = -iX.
assert abs(num("U = quantumgate('Rx', pi); x = U(1,2);") + 1j) < 1e-12
assert abs(num("U = quantumgate('Rx', pi); x = U(1,1);")) < 1e-12
# Rz(pi/2) = diag(exp(-i pi/4), exp(i pi/4)).
assert abs(num("U = quantumgate('Rz', pi/2); x = U(2,2);")
           - complex(s, s)) < 1e-12
# U3(pi, 0, pi) = X (hand-derived in the phase notes).
assert abs(num("U = quantumgate('U3', pi, 0, pi); x = U(1,2);")
           - 1) < 1e-12
assert abs(num("U = quantumgate('U3', pi, 0, pi); x = U(1,1);")) < 1e-12
# T gate phase and determinant of X is -1, trace of H is 0.
assert abs(num("U = quantumgate('T'); x = U(2,2);")
           - complex(s, s)) < 1e-12
assert abs(num("[U, info] = quantumgate('X'); x = info.determinant;")
           + 1) < 1e-12
assert abs(num("[U, info] = quantumgate('H'); x = info.trace;")) < 1e-12
# CNOT (control = qubit 1, most significant): |10> -> |11>,
# |01> unchanged.  Basis order |00>,|01>,|10>,|11>.
assert abs(num("U = quantumgate('CNOT'); x = U(4,3);") - 1) < 1e-12
assert abs(num("U = quantumgate('CNOT'); x = U(2,2);") - 1) < 1e-12
assert abs(num("U = quantumgate('CNOT'); x = U(3,3);")) < 1e-12
# CZ flips only |11>; SWAP exchanges |01> and |10>.
assert abs(num("U = quantumgate('CZ'); x = U(4,4);") + 1) < 1e-12
assert abs(num("U = quantumgate('SWAP'); x = U(3,2);") - 1) < 1e-12
assert abs(num("U = quantumgate('SWAP'); x = U(2,3);") - 1) < 1e-12
# iSWAP: |01> -> i|10>.
assert abs(num("U = quantumgate('iSWAP'); x = U(3,2);") - 1j) < 1e-12
# Toffoli flips the target only for |110> <-> |111> (columns 7, 8).
assert abs(num("U = quantumgate('Toffoli'); x = U(8,7);") - 1) < 1e-12
assert abs(num("U = quantumgate('Toffoli'); x = U(7,7);")) < 1e-12
assert abs(num("U = quantumgate('Toffoli'); x = U(6,6);") - 1) < 1e-12
# Fredkin swaps the last two qubits only when the control is 1:
# |101> (column 6) -> |110> (row 7); |001> (column 2) unchanged.
assert abs(num("U = quantumgate('Fredkin'); x = U(7,6);") - 1) < 1e-12
assert abs(num("U = quantumgate('Fredkin'); x = U(2,2);") - 1) < 1e-12
# Controlled phase CP(pi) = CZ.
assert abs(num("U = quantumgate('CP', pi); x = U(4,4);") + 1) < 1e-12
# info fields.
assert num("[U, info] = quantumgate('CCX'); x = info.nQubits;") == 3
assert val("[U, info] = quantumgate('H'); x = info.name;", "x") == "H"
assert bool(val("[U, info] = quantumgate('H'); x = info.isUnitary;",
                "x")[0, 0]) is True
expect_error("U = quantumgate('bogus');")
expect_error("U = quantumgate('Rx');")
expect_error("U = quantumgate('H', 1);")
expect_error("U = quantumgate('U3', 1, 2);")
expect_error("U = quantumgate(3);")
print("phase 761 quantumgate: all tests passed")
