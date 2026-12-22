#!/usr/bin/env python3
"""Phase 763 tests: grover. Exact small cases + the sin^2 law."""
import math

from mr import run_source, EvalError


def val(src, var):
    return run_source(src).env[var]


def num(src, var="x"):
    return float(val(src, var)[0, 0].real)


def expect_error(src):
    try:
        run_source(src)
    except EvalError:
        return
    raise AssertionError(f"expected EvalError: {src}")

# Two qubits, one marked: a single iteration is exact.
src = "[psi, p, info] = grover(2, 4); "
assert abs(num(src + "x = p(4);") - 1) < 1e-12
assert abs(num(src + "x = p(1);")) < 1e-12
assert abs(num(src + "x = psi(4);") - 1) < 1e-12
assert num(src + "x = info.iterations;") == 1
assert num(src + "x = info.optimalIterations;") == 1
# Three qubits, one marked: optimal k = floor(pi/4*sqrt(8)) = 2 and
# success = sin^2(5*asin(1/sqrt(8))) (independent formula).
want = math.sin(5 * math.asin(1 / math.sqrt(8))) ** 2
src3 = "[psi, p, info] = grover(3, 1); "
assert num(src3 + "x = info.iterations;") == 2
assert abs(num(src3 + "x = info.successProb;") - want) < 1e-12
assert abs(num(src3 + "x = info.theoreticalProb;") - want) < 1e-12
assert abs(num(src3 + "x = p(1);") - want) < 1e-12
# Unmarked states share the remainder equally.
assert abs(num(src3 + "x = p(2);") - (1 - want) / 7) < 1e-12
assert abs(num(src3 + "x = p(8);") - (1 - want) / 7) < 1e-12
# Zero iterations: uniform probabilities 1/8.
assert abs(num("[psi, p] = grover(3, 5, 0); x = p(5);")
           - 0.125) < 1e-12
# Two marked of eight: theta = asin(1/2) = pi/6, one iteration
# gives sin^2(3*pi/6) = 1 exactly.
srcm = "[psi, p, info] = grover(3, [1 8]); "
assert num(srcm + "x = info.iterations;") == 1
assert abs(num(srcm + "x = info.successProb;") - 1) < 1e-12
assert abs(num(srcm + "x = p(1);") - 0.5) < 1e-12
# Overshooting hurts: k = 4 on 3 qubits/1 marked is worse than k=2.
over = math.sin(9 * math.asin(1 / math.sqrt(8))) ** 2
assert abs(num("[psi, p, info] = grover(3, 1, 4); "
               "x = info.successProb;") - over) < 1e-12
assert over < want
# Probabilities sum to one (checked inside the language).
assert abs(num("[psi, p] = grover(4, [3 7 11]); x = sum(p);")
           - 1) < 1e-12
expect_error("[psi, p] = grover(2, 5);")
expect_error("[psi, p] = grover(2, [1 1]);")
expect_error("[psi, p] = grover(0, 1);")
expect_error("[psi, p] = grover(3, 1, -1);")
expect_error("[psi, p] = grover(13, 1);")
print("phase 763 grover: all tests passed")
