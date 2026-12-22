#!/usr/bin/env python3
"""Phase 765 tests: vqe. Exact ground energies known by hand.

Each case runs once; the optimiser is the expensive part.
"""
import math

from mr import run_source, EvalError


def run(src):
    env = run_source(src).env
    return float(env["E"][0, 0].real), env["info"].data[0][0]


def field(info, name):
    return float(info[name][0, 0].real)


def prob(info, k):
    return abs(info["state"][k - 1, 0]) ** 2


def expect_error(src):
    try:
        run_source(src)
    except EvalError:
        return
    raise AssertionError(f"expected EvalError: {src}")

# H = X: ground energy -1, ground state (|0>-|1>)/sqrt(2).
E, info = run("[E, params, info] = vqe([0 1; 1 0]);")
assert abs(E + 1) < 1e-6
assert abs(field(info, "exactEnergy") + 1) < 1e-12
assert field(info, "error") < 1e-6
assert abs(prob(info, 1) - 0.5) < 1e-4
assert abs(prob(info, 2) - 0.5) < 1e-4
assert field(info, "groundFidelity") > 0.999
assert field(info, "nParams") == 5
# H = Z: ground energy -1 with all weight on |1>.
E, info = run("[E, params, info] = vqe([1 0; 0 -1]);")
assert abs(E + 1) < 1e-6
assert abs(prob(info, 2) - 1) < 1e-4
# H = Y (complex Hermitian): ground energy -1; this needs the Rz
# part of the ansatz, a real-only ansatz would stop at 0.
E, info = run("[E, params, info] = vqe([0 -1i; 1i 0]);")
assert abs(E + 1) < 1e-6
# Two-qubit transverse-field Ising H = -Z Z - 0.5*(X I + I X),
# written out by hand; exact ground energy is -sqrt(2).
ham = ("[-1 -0.5 -0.5 0; -0.5 1 0 -0.5; "
       "-0.5 0 1 -0.5; 0 -0.5 -0.5 -1]")
E, info = run(f"[E, params, info] = vqe({ham});")
assert abs(field(info, "exactEnergy") + math.sqrt(2)) < 1e-12
assert abs(E + math.sqrt(2)) < 1e-5
assert field(info, "nQubits") == 2
assert field(info, "error") < 1e-5
# Variational principle: E never below the exact energy (beyond
# rounding), checked on a diagonal Hamiltonian with ground -3.
E, info = run("[E, params, info] = vqe(diag([2 -3 0.5 1]));")
assert abs(E + 3) < 1e-6
assert E - field(info, "exactEnergy") > -1e-9
expect_error("[E, p, info] = vqe([0 1; 0 0]);")
expect_error("[E, p, info] = vqe(eye(3));")
expect_error("[E, p, info] = vqe([0 1; 1 0], 0);")
expect_error("[E, p, info] = vqe([0 1 0; 1 0 0]);")
print("phase 765 vqe: all tests passed")
