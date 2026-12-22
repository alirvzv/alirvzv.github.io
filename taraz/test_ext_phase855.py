#!/usr/bin/env python3
"""Phase 855 tests: mixednash. Textbook equilibria by hand."""
import numpy as np

from mr import run_source, EvalError


def run(src):
    env = run_source(src).env
    return env["eq"].data[0][0], env["info"].data[0][0]


def expect_error(src):
    try:
        run_source(src)
    except EvalError:
        return
    raise AssertionError(f"expected EvalError: {src}")


# Matching pennies (zero-sum): value 0, both mix 50/50.
eq, info = run("[eq, info] = mixednash([1 -1; -1 1]);")
assert abs(eq["value"][0, 0]) < 1e-9
assert np.allclose(eq["rowMix"][0], [0.5, 0.5], atol=1e-9)
assert np.allclose(eq["colMix"][0], [0.5, 0.5], atol=1e-9)
assert eq["exploitability"][0, 0] < 1e-9
assert eq["pureNash"].shape[0] == 0
# Rock-paper-scissors: uniform, value 0.
eq, _ = run("[eq, info] = mixednash([0 -1 1; 1 0 -1; -1 1 0]);")
assert np.allclose(eq["rowMix"][0], [1 / 3] * 3, atol=1e-8)
assert abs(eq["value"][0, 0]) < 1e-9
# Prisoner's dilemma: unique pure equilibrium (defect, defect).
eq, _ = run("[eq, info] = mixednash([3 0; 5 1], [3 5; 0 1]);")
assert eq["nEquilibria"][0, 0] == 1
assert eq["pureNash"].tolist() == [[2, 2]]
assert np.allclose(eq["rowMix"][0], [0, 1], atol=1e-9)
assert eq["rowPayoff"][0, 0] == 1
# Battle of the sexes: three equilibria, two pure + one mixed
# with row (2/3,1/3), col (1/3,2/3).
eq, _ = run("[eq, info] = mixednash([2 0; 0 1], [1 0; 0 2]);")
assert eq["nEquilibria"][0, 0] == 3, eq["allRowMix"]
assert sorted(map(tuple, eq["pureNash"].tolist())) == [(1, 1), (2, 2)]
mixed = [k for k in range(3)
         if 0.01 < eq["allRowMix"][k, 0] < 0.99]
assert len(mixed) == 1
k = mixed[0]
assert np.allclose(eq["allRowMix"][k], [2 / 3, 1 / 3], atol=1e-9)
assert np.allclose(eq["allColMix"][k], [1 / 3, 2 / 3], atol=1e-9)
assert np.all(eq["exploitability"][0] < 1e-7)
# Coordination game mixed equilibrium is (1/2, 1/2).
eq, _ = run("[eq, info] = mixednash([1 0; 0 1], [1 0; 0 1]);")
assert eq["nEquilibria"][0, 0] == 3
# QRE: lambda=0 gives uniform play; large lambda in the
# prisoner's dilemma approaches defect/defect.
eq, _ = run("[eq, info] = mixednash([3 0; 5 1], [3 5; 0 1], 0);")
assert np.allclose(eq["qreRow"][0], [0.5, 0.5], atol=1e-9)
eq, _ = run("[eq, info] = mixednash([3 0; 5 1], [3 5; 0 1], 50);")
assert eq["qreRow"][0, 1] > 0.99 and eq["qreCol"][0, 1] > 0.99
assert eq["qreExploitability"][0, 0] < 0.05
# QRE exploitability shrinks as lambda grows (prisoner's
# dilemma; in symmetric matching pennies the QRE is exactly
# uniform at every lambda, so exploitability is identically 0).
expl = []
for lam in (0.5, 2, 8):
    eq, _ = run(f"[eq, info] = mixednash([3 0; 5 1], "
                f"[3 5; 0 1], {lam});")
    expl.append(eq["qreExploitability"][0, 0])
assert expl[0] > expl[1] > expl[2], expl
expect_error("[eq, info] = mixednash([1 2; 3 4], [1 2 3]);")
expect_error("[eq, info] = mixednash(ones(9));")
expect_error("[eq, info] = mixednash([1 -1; -1 1], [-1 1; 1 -1], -1);")
print("phase 855 mixednash: all tests passed")
