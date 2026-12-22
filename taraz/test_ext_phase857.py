#!/usr/bin/env python3
"""Phase 857 tests: pokerequity.

Exact cases are certain by construction (royal flush, board
plays); Monte-Carlo references are the textbook preflop values
(aces vs one random hand ~0.85, aces vs kings ~0.82).
"""
from mr import run_source, EvalError


def run(src, var="equity"):
    env = run_source(src).env
    return float(env[var][0, 0]), env["info"].data[0][0]


def expect_error(src):
    try:
        run_source(src)
    except EvalError:
        return
    raise AssertionError(f"expected EvalError: {src}")


# Royal flush on the flop: As Ks on Qs Js Ts cannot lose or tie.
eq, info = run("[equity, info] = pokerequity([14 1; 13 1], "
               "[12 1; 11 1; 10 1], [14 2; 14 3]);")
assert eq == 1.0 and info["exact"][0, 0] == 1
assert info["trials"][0, 0] == 990  # C(45,2) board completions
assert info["heroCategoryProb"][0, 8] == 1  # straight flush
# Royal flush on the board: both play the board, always a tie.
eq, info = run("[equity, info] = pokerequity([2 2; 3 3], "
               "[14 1; 13 1; 12 1; 11 1; 10 1], [14 2; 14 3]);")
assert eq == 0.5 and info["tieProb"][0, 0] == 1
# Quads on board, hero ace kicker beats opponent king kicker.
eq, info = run("[equity, info] = pokerequity([14 2; 2 3], "
               "[9 1; 9 2; 9 3; 9 4; 5 1], [13 2; 3 3]);")
assert eq == 1.0
# Same board, both ace kickers: tie.
eq, info = run("[equity, info] = pokerequity([14 2; 2 3], "
               "[9 1; 9 2; 9 3; 9 4; 5 1], [14 3; 3 3]);")
assert eq == 0.5
# Pocket aces vs one random hand preflop ~ 0.852.
eq, info = run("[equity, info] = pokerequity([14 1; 14 2], [], 1, "
               "20000, 7);")
assert abs(eq - 0.852) < 0.02, eq
assert abs(info["winProb"][0, 0] + info["tieProb"][0, 0]
           + info["lossProb"][0, 0] - 1) < 1e-12
assert info["stdErr"][0, 0] < 0.01
# Aces vs kings exact enumeration preflop is C(48,5) boards --
# too many; use the flop instead: aces on a dry flop vs kings.
eq, info = run("[equity, info] = pokerequity([14 1; 14 2], "
               "[2 3; 7 4; 9 3], [13 1; 13 2]);")
assert 0.85 < eq < 0.98, eq
# More opponents dilute equity.
eq1, _ = run("[equity, info] = pokerequity([14 1; 14 2], [], 1, "
             "10000, 5);")
eq5, _ = run("[equity, info] = pokerequity([14 1; 14 2], [], 5, "
             "10000, 5);")
assert eq5 < eq1 - 0.15
# Weak hand 7-2 offsuit vs one random hand is below 0.4.
eq, _ = run("[equity, info] = pokerequity([7 1; 2 2], [], 1, "
            "20000, 9);")
assert 0.30 < eq < 0.40, eq
# Reproducible under the same seed.
eq_a, _ = run("[equity, info] = pokerequity([13 1; 12 1], "
              "[11 1; 4 2; 4 3], 2, 5000, 42);")
eq_b, _ = run("[equity, info] = pokerequity([13 1; 12 1], "
              "[11 1; 4 2; 4 3], 2, 5000, 42);")
assert eq_a == eq_b
expect_error("[equity, info] = pokerequity([14 1; 14 1], [], 1);")
expect_error("[equity, info] = pokerequity([15 1; 14 2], [], 1);")
expect_error("[equity, info] = pokerequity([14 1; 13 1], "
             "[12 1; 11 1], 1);")
expect_error("[equity, info] = pokerequity([14 1], [], 1);")
print("phase 857 pokerequity: all tests passed")
