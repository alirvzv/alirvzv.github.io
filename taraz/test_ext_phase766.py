#!/usr/bin/env python3
"""Phase 766 tests: qaoa. Hand-known MaxCut optima.

Each case runs once; angle optimisation is the expensive part.
"""
from mr import run_source, EvalError


def run(src):
    env = run_source(src).env
    return (float(env["cut"][0, 0].real), env["x"],
            env["info"].data[0][0])


def field(info, name):
    return float(info[name][0, 0].real)


def expect_error(src):
    try:
        run_source(src)
    except EvalError:
        return
    raise AssertionError(f"expected EvalError: {src}")

# Single edge: optimum 1 and p=1 QAOA reaches it exactly
# (gamma = pi/2, beta = pi/8 up to symmetry).
cut, x, info = run("[cut, x, info] = qaoa([0 1; 1 0], 1);")
assert abs(cut - 1) < 1e-6
assert field(info, "optimalCut") == 1
assert abs(field(info, "approxRatio") - 1) < 1e-6
assert field(info, "bestCut") == 1
assert x[0, 0] != x[0, 1]
# Triangle: optimum 2, p=1 reaches expected cut 2 as well.
cut, x, info = run(
    "[cut, x, info] = qaoa([0 1 1; 1 0 1; 1 1 0], 1);")
assert field(info, "optimalCut") == 2
assert abs(cut - 2) < 1e-6
assert field(info, "bestCut") == 2
# Square cycle C4: optimum 4; p=1 expected cut is exactly 3
# (each of 4 edges cut with probability 3/4 at the optimum).
w4 = "[0 1 0 1; 1 0 1 0; 0 1 0 1; 1 0 1 0]"
cut, x, info = run(f"[cut, x, info] = qaoa({w4}, 1);")
assert field(info, "optimalCut") == 4
assert abs(cut - 3) < 1e-6
assert abs(field(info, "approxRatio") - 0.75) < 1e-6
# Odd cycle C5: optimum 4; p=1 expected cut 15/4 = 3.75.
w5 = "[0 1 0 0 1; 1 0 1 0 0; 0 1 0 1 0; 0 0 1 0 1; 1 0 0 1 0]"
cut, x, info = run(f"[cut, x, info] = qaoa({w5}, 1);")
assert field(info, "optimalCut") == 4
assert abs(cut - 3.75) < 1e-6
# Weighted path 1-2 (weight 3), 2-3 (weight 1): optimum 4 with
# the middle node opposite both ends; p=2 must not do worse
# than p=1 on the same graph (more layers, nested family).
wp = "[0 3 0; 3 0 1; 0 1 0]"
cut1, _, info1 = run(f"[cut, x, info] = qaoa({wp}, 1);")
cut2, x2, info2 = run(f"[cut, x, info] = qaoa({wp}, 2);")
assert field(info2, "optimalCut") == 4
assert cut2 >= cut1 - 1e-9
assert cut2 <= 4 + 1e-9
assert field(info2, "bestCut") == 4
# Probabilities are a distribution.
probs = info2["probabilities"]
assert abs(float(probs.sum()) - 1) < 1e-12
expect_error("[cut, x, info] = qaoa([0 2; 1 0], 1);")
expect_error("[cut, x, info] = qaoa([1 1; 1 0], 1);")
expect_error("[cut, x, info] = qaoa([0 -1; -1 0], 1);")
expect_error("[cut, x, info] = qaoa([0 1; 1 0], 0);")
expect_error("[cut, x, info] = qaoa([0 1 0; 1 0 1], 1);")
print("phase 766 qaoa: all tests passed")
