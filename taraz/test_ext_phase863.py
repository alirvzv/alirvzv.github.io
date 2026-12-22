#!/usr/bin/env python3
"""Phase 863 tests: stablematching.  Hand-traced Gale-Shapley,
plus an independent blocking-pair audit in the test itself."""
import random

from mr import run_source, EvalError


def run(src, var):
    env = run_source(src).env
    return env[var], env["info"].data[0][0]


def row(arr):
    return [int(v) for v in arr[0]]


def field(info, name):
    return float(info[name][0, 0].real)


def expect_error(src):
    try:
        run_source(src)
    except EvalError:
        return
    raise AssertionError(f"expected EvalError: {src}")


def blocking_pairs(prop, recv, match):
    m, n = len(prop), len(recv)
    prank = [[0] * n for _ in range(m)]
    for i, r in enumerate(prop):
        for rank, x in enumerate(r):
            prank[i][x - 1] = rank
    rrank = [[0] * m for _ in range(n)]
    for j, r in enumerate(recv):
        for rank, x in enumerate(r):
            rrank[j][x - 1] = rank
    partner = [0] * n
    for p, r in enumerate(match):
        if r:
            partner[r - 1] = p + 1
    count = 0
    for p in range(m):
        for r in range(n):
            if match[p] == r + 1:
                continue
            p_wants = match[p] == 0 or \
                prank[p][r] < prank[p][match[p] - 1]
            q = partner[r]
            r_wants = q == 0 or rrank[r][p] < rrank[r][q - 1]
            if p_wants and r_wants:
                count += 1
    return count

# Hand trace in the module design: match [2 1 3], 6 proposals.
match, info = run(
    "[match, info] = stablematching([1 2 3; 1 3 2; 2 1 3], "
    "[2 1 3; 1 3 2; 1 2 3]);", "match")
assert row(match) == [2, 1, 3]
assert field(info, "proposals") == 6
assert field(info, "blockingPairs") == 0
assert row(info["receiverMatch"]) == [2, 1, 3]
assert row(info["proposerRank"]) == [2, 1, 3]
# 2x2 where the proposing side decides everything.
match, info = run(
    "[match, info] = stablematching([1 2; 2 1], [2 1; 1 2]);",
    "match")
assert row(match) == [1, 2]
match, info = run(
    "[match, info] = stablematching([1 2; 2 1], [2 1; 1 2], "
    "'receiver');", "match")
assert row(match) == [2, 1]
assert info["proposingSide"] == "receiver"
# Rectangular: 3 proposers, 2 receivers; proposer 3 is rejected
# by both (both rank him last) and stays unmatched.
match, info = run(
    "[match, info] = stablematching([1 2; 1 2; 1 2], "
    "[1 2 3; 1 2 3]);", "match")
assert row(match) == [1, 2, 0]
assert field(info, "matched") == 2
assert field(info, "blockingPairs") == 0
# Seeded random markets: stability audited independently here,
# and proposer-proposing must weakly dominate receiver-proposing
# for every proposer (lattice theorem).
rng = random.Random(863)
for trial in range(6):
    n = 7
    prop = [rng.sample(range(1, n + 1), n) for _ in range(n)]
    recv = [rng.sample(range(1, n + 1), n) for _ in range(n)]
    def mat(rows):
        return "[" + "; ".join(
            " ".join(map(str, r)) for r in rows) + "]"
    src = (f"[match, info] = stablematching({mat(prop)}, "
           f"{mat(recv)});")
    match, info = run(src, "match")
    got = row(match)
    assert sorted(got) == list(range(1, n + 1))
    assert blocking_pairs(prop, recv, got) == 0
    src = (f"[match, info] = stablematching({mat(prop)}, "
           f"{mat(recv)}, 'receiver');")
    match2, info2 = run(src, "match")
    got2 = row(match2)
    assert blocking_pairs(prop, recv, got2) == 0
    for p in range(n):
        assert prop[p].index(got[p]) <= prop[p].index(got2[p])
expect_error("[match, info] = stablematching([1 1], [1; 1]);")
expect_error("[match, info] = stablematching([1 2], [1 2]);")
expect_error(
    "[match, info] = stablematching([1 2; 2 1], [1 2; 2 1], 'x');")
print("phase 863 stablematching: all tests passed")
