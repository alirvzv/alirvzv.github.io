#!/usr/bin/env python3
"""Phase 769 tests: errorcorrection. Syndromes known by hand."""
from mr import run_source, EvalError


def run(src):
    env = run_source(src).env
    return env["psiOut"], env["info"].data[0][0]


def field(info, name):
    return float(info[name][0, 0].real)


def syndrome(info):
    return [int(v) for v in info["syndrome"][0]]


def expect_error(src):
    try:
        run_source(src)
    except EvalError:
        return
    raise AssertionError(f"expected EvalError: {src}")

# Bit-flip code, X on qubit 2: stabilisers ZZI and IZZ give
# syndrome [1,1] (both anticommute), correction X on qubit 2.
out, info = run(
    "[psiOut, info] = errorcorrection([0.6;0.8], 'bitflip', 2, 'X');")
assert syndrome(info) == [1, 1]
assert field(info, "correctionQubit") == 2
assert info["correctionType"] == "X"
assert abs(field(info, "fidelity") - 1) < 1e-12
assert abs(out[0, 0] - 0.6) < 1e-12
assert abs(out[1, 0] - 0.8) < 1e-12
# X on qubit 1: syndrome [1,0].  X on qubit 3: [0,1].
out, info = run(
    "[psiOut, info] = errorcorrection([0.6;0.8], 'bitflip', 1, 'X');")
assert syndrome(info) == [1, 0]
assert abs(field(info, "fidelity") - 1) < 1e-12
out, info = run(
    "[psiOut, info] = errorcorrection([0.6;0.8], 'bitflip', 3, 'X');")
assert syndrome(info) == [0, 1]
assert abs(field(info, "fidelity") - 1) < 1e-12
# Phase error in the bit-flip code is NOT correctable: syndrome
# [0,0], decoded state [0.6;-0.8], fidelity (0.36-0.64)^2.
out, info = run(
    "[psiOut, info] = errorcorrection([0.6;0.8], 'bitflip', 1, 'Z');")
assert syndrome(info) == [0, 0]
assert bool(info["correctable"][0, 0]) is False
assert abs(out[1, 0] + 0.8) < 1e-12
assert abs(field(info, "fidelity") - 0.0784) < 1e-12
# Phase-flip code corrects Z on any qubit (syndrome [1,1] for
# the middle qubit) and not X.
out, info = run(
    "[psiOut, info] = "
    "errorcorrection([0.6;0.8], 'phaseflip', 2, 'Z');")
assert syndrome(info) == [1, 1]
# Y shares this syndrome but is not equivalent; the decoder must
# choose Z, the code's correctable letter.
assert info["correctionType"] == "Z"
assert abs(field(info, "fidelity") - 1) < 1e-12
out, info = run(
    "[psiOut, info] = "
    "errorcorrection([0.6;0.8], 'phaseflip', 2, 'X');")
assert bool(info["correctable"][0, 0]) is False
assert field(info, "fidelity") < 0.5
# Shor code corrects every single-qubit Pauli: spot-check X, Y, Z
# on different qubits, including a complex logical state.
for qubit, pauli in ((1, "X"), (5, "Y"), (9, "Z"), (4, "Y")):
    out, info = run(
        "[psiOut, info] = errorcorrection([0.6;0.8], 'shor', "
        f"{qubit}, '{pauli}');")
    assert abs(field(info, "fidelity") - 1) < 1e-12, (qubit, pauli)
    assert abs(out[0, 0] - 0.6) < 1e-12
    assert abs(out[1, 0] - 0.8) < 1e-12
    assert field(info, "nQubits") == 9
    assert len(syndrome(info)) == 8
out, info = run(
    "[psiOut, info] = errorcorrection([1;1i]/sqrt(2), 'shor', 7, 'Y');")
assert abs(field(info, "fidelity") - 1) < 1e-12
assert abs(out[1, 0] - 1j / 2 ** 0.5) < 1e-12
# No error: syndrome all zero, state untouched.
out, info = run("[psiOut, info] = errorcorrection([0.6;0.8]);")
assert syndrome(info) == [0] * 8
assert abs(field(info, "fidelity") - 1) < 1e-12
expect_error(
    "[psiOut, info] = errorcorrection([0.6;0.8], 'steane', 1, 'X');")
expect_error(
    "[psiOut, info] = errorcorrection([0.6;0.8], 'bitflip', 4, 'X');")
expect_error(
    "[psiOut, info] = errorcorrection([1;1], 'shor', 1, 'X');")
expect_error(
    "[psiOut, info] = errorcorrection([0.6;0.8], 'shor', 1, 'W');")
print("phase 769 errorcorrection: all tests passed")
