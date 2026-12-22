#!/usr/bin/env python3
"""Phase 768 tests: entanglement. Hand-known measures."""
import math

from mr import run_source, EvalError


def run(src):
    env = run_source(src).env
    return float(env["E"][0, 0].real), env["info"].data[0][0]


def field(info, name):
    return float(info[name][0, 0].real)


def expect_error(src):
    try:
        run_source(src)
    except EvalError:
        return
    raise AssertionError(f"expected EvalError: {src}")

# Bell state: entropy 1 bit, Schmidt 1/sqrt(2) twice, concurrence
# 1, negativity 1/2, reduced state I/2 (purity 1/2).
E, info = run("[E, info] = entanglement([1;0;0;1]/sqrt(2));")
assert abs(E - 1) < 1e-12
assert abs(field(info, "concurrence") - 1) < 1e-12
assert abs(field(info, "negativity") - 0.5) < 1e-12
assert field(info, "schmidtRank") == 2
coeffs = info["schmidtCoeffs"][0]
assert abs(coeffs[0] - 1 / math.sqrt(2)) < 1e-12
assert abs(coeffs[1] - 1 / math.sqrt(2)) < 1e-12
assert abs(field(info, "purity") - 0.5) < 1e-12
assert bool(info["isEntangled"][0, 0]) is True
assert info["kind"] == "pure"
# Product state |00>: everything zero, rank 1.
E, info = run("[E, info] = entanglement([1;0;0;0]);")
assert abs(E) < 1e-12
assert abs(field(info, "concurrence")) < 1e-12
assert abs(field(info, "negativity")) < 1e-12
assert field(info, "schmidtRank") == 1
assert bool(info["isEntangled"][0, 0]) is False
# Partially entangled sqrt(0.8)|00> + sqrt(0.2)|11>: entropy is
# the binary entropy H2(0.8), concurrence 2*sqrt(0.8*0.2) = 0.8.
h2 = -0.8 * math.log2(0.8) - 0.2 * math.log2(0.2)
E, info = run(
    "[E, info] = entanglement([sqrt(0.8);0;0;sqrt(0.2)]);")
assert abs(E - h2) < 1e-12
assert abs(field(info, "concurrence") - 0.8) < 1e-12
# Singlet (|01>-|10>)/sqrt(2) is maximally entangled too.
E, info = run("[E, info] = entanglement([0;1;-1;0]/sqrt(2));")
assert abs(E - 1) < 1e-12
assert abs(field(info, "concurrence") - 1) < 1e-12
# Three qubits split [2 4]: GHZ has entropy 1 across the cut.
E, info = run(
    "[E, info] = entanglement([1;0;0;0;0;0;0;1]/sqrt(2), [2 4]);")
assert abs(E - 1) < 1e-12
assert field(info, "dimA") == 2
assert field(info, "dimB") == 4
# Maximally mixed rho = I/4: separable, concurrence and
# negativity 0, reduced entropy 1 (mixedness, not entanglement).
E, info = run("[E, info] = entanglement(eye(4)/4);")
assert info["kind"] == "mixed"
assert abs(field(info, "concurrence")) < 1e-12
assert abs(field(info, "negativity")) < 1e-12
assert abs(E - 1) < 1e-12
assert bool(info["isEntangled"][0, 0]) is False
# Werner-like rho = 0.5|Bell><Bell| + 0.5*I/4: concurrence is
# max(0, (3p-1)/2) with p = 0.5, i.e. 0.25.
rho = ("[0.375 0 0 0.25; 0 0.125 0 0; 0 0 0.125 0; "
       "0.25 0 0 0.375]")
E, info = run(f"[E, info] = entanglement({rho});")
assert abs(field(info, "concurrence") - 0.25) < 1e-12
assert field(info, "negativity") > 0
assert bool(info["isEntangled"][0, 0]) is True
expect_error("[E, info] = entanglement([1;1;0;0]);")
expect_error("[E, info] = entanglement([1;0;0;0;0;0]);")
expect_error("[E, info] = entanglement(eye(4));")
expect_error("[E, info] = entanglement(diag([1.2 -0.2 0 0]));")
print("phase 768 entanglement: all tests passed")
