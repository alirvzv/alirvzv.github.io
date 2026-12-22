#!/usr/bin/env python3
"""Phase 767 tests: teleportation. Every branch, exact values."""
import math

from mr import run_source, EvalError


def run(src):
    env = run_source(src).env
    return env["psiOut"], env["info"].data[0][0]


def expect_error(src):
    try:
        run_source(src)
    except EvalError:
        return
    raise AssertionError(f"expected EvalError: {src}")

# psi = 0.6|0> + 0.8|1>: all four outcomes have probability 1/4
# and every corrected branch equals psi exactly.
out, info = run("[psiOut, info] = teleportation([0.6; 0.8], 1);")
probs = info["probabilities"][0]
for p in probs:
    assert abs(p - 0.25) < 1e-12
branches = info["branchStates"]
for col in range(4):
    assert abs(branches[0, col] - 0.6) < 1e-12
    assert abs(branches[1, col] - 0.8) < 1e-12
assert abs(float(info["fidelity"][0, 0].real) - 1) < 1e-12
assert info["correction"] == "I"
# Raw (uncorrected) branch for outcome 2 (bits 01) is X*psi,
# outcome 3 (bits 10) is Z*psi, and outcome 4 is X*Z*psi =
# [-0.8; 0.6], since the correction applied there is Z after X.
raw = info["rawStates"]
assert abs(raw[0, 1] - 0.8) < 1e-12
assert abs(raw[1, 1] - 0.6) < 1e-12
assert abs(raw[0, 2] - 0.6) < 1e-12
assert abs(raw[1, 2] + 0.8) < 1e-12
assert abs(raw[0, 3] + 0.8) < 1e-12
assert abs(raw[1, 3] - 0.6) < 1e-12
# Choosing outcome 4 still returns psi, with correction ZX.
out, info = run("[psiOut, info] = teleportation([0.6; 0.8], 4);")
assert abs(out[0, 0] - 0.6) < 1e-12
assert abs(out[1, 0] - 0.8) < 1e-12
assert info["correction"] == "ZX"
# Complex phase survives: psi = (|0> + i|1>)/sqrt(2).
s = 1 / math.sqrt(2)
out, info = run(
    "[psiOut, info] = teleportation([1; 1i]/sqrt(2), 3);")
assert abs(out[0, 0] - s) < 1e-12
assert abs(out[1, 0] - 1j * s) < 1e-12
assert info["correction"] == "Z"
# Basis states teleport trivially but exactly.
out, info = run("[psiOut, info] = teleportation([0; 1], 2);")
assert abs(out[0, 0]) < 1e-12
assert abs(out[1, 0] - 1) < 1e-12
expect_error("[psiOut, info] = teleportation([1; 1]);")
expect_error("[psiOut, info] = teleportation([0.6; 0.8], 5);")
expect_error("[psiOut, info] = teleportation([1; 0; 0]);")
print("phase 767 teleportation: all tests passed")
