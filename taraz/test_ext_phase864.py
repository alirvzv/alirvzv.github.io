#!/usr/bin/env python3
"""Phase 864 tests: voting.  Hand-counted elections."""
from mr import run_source, EvalError


def run(src, var):
    env = run_source(src).env
    return env[var], env["info"].data[0][0]


def row(arr):
    return [float(v) for v in arr[0]]


def field(info, name):
    return float(info[name][0, 0].real)


def expect_error(src):
    try:
        run_source(src)
    except EvalError:
        return
    raise AssertionError(f"expected EvalError: {src}")

# 3 voters A>B>C, 2 voters B>C>A.  Borda (2,1,0): A=6, B=7, C=2
# so Borda picks B; plurality A=3,B=2; IRV drops C then A wins
# 3-2; pairwise A beats B and C 3-2, so A is Condorcet winner
# and the headline winner -- the rules genuinely disagree.
winner, info = run(
    "[winner, info] = voting([1 2 3; 1 2 3; 1 2 3; 2 3 1; 2 3 1]);",
    "winner")
assert float(winner[0, 0]) == 1
assert row(info["bordaScores"]) == [6, 7, 2]
assert field(info, "bordaWinner") == 2
assert row(info["pluralityScores"]) == [3, 2, 0]
assert field(info, "pluralityWinner") == 1
assert field(info, "irvWinner") == 1
assert field(info, "condorcetWinner") == 1
assert [[float(v) for v in r] for r in info["pairwise"]] == \
    [[0, 3, 3], [2, 0, 5], [2, 0, 0]]
assert row(info["copelandScores"]) == [2, 1, 0]
rounds = [[float(v) for v in r] for r in info["irvRounds"]]
assert rounds[0] == [3, 2, 0]
assert rounds[1] == [3, 2, -1]
# Condorcet cycle A>B>C, B>C>A, C>A>B: no Condorcet winner,
# Borda tied 3-3-3 -> lowest index; IRV eliminates C (tie at 1,
# highest index) and A then beats B 2-1.
winner, info = run(
    "[winner, info] = voting([1 2 3; 2 3 1; 3 1 2]);", "winner")
assert field(info, "condorcetWinner") == 0
assert row(info["bordaScores"]) == [3, 3, 3]
assert float(winner[0, 0]) == 1
assert field(info, "irvWinner") == 1
assert row(info["copelandScores"]) == [1, 1, 1]
# IRV transfer decides: 4x A>B>C, 3x B>C>A, 2x C>B>A.
# Plurality A; IRV drops C, its 2 votes move to B: B wins 5-4.
# Pairwise B beats A 5-4 and C 7-2: B is Condorcet winner too.
ballots = ([[1, 2, 3]] * 4 + [[2, 3, 1]] * 3 + [[3, 2, 1]] * 2)
src = ("[winner, info] = voting([" + "; ".join(
    " ".join(map(str, b)) for b in ballots) + "]);")
winner, info = run(src, "winner")
assert field(info, "pluralityWinner") == 1
assert field(info, "irvWinner") == 2
assert field(info, "condorcetWinner") == 2
assert float(winner[0, 0]) == 2
rounds = [[float(v) for v in r] for r in info["irvRounds"]]
assert rounds[0] == [4, 3, 2]
assert rounds[1] == [4, 5, -1]
expect_error("[winner, info] = voting([1 1 2; 1 2 3]);")
expect_error("[winner, info] = voting([1; 1]);")
print("phase 864 voting: all tests passed")
