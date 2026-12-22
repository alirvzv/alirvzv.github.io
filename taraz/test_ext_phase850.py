#!/usr/bin/env python3
"""Phase 850 tests: roundrobin.

Independent checks: every pair meets once per leg, each round is
a permutation, venues are antisymmetric, break count recomputed
from opp in the test.
"""
from itertools import combinations

from mr import run_source, EvalError


def run(src, var="opp"):
    env = run_source(src).env
    return env[var], env["info"].data[0][0]


def expect_error(src):
    try:
        run_source(src)
    except EvalError:
        return
    raise AssertionError(f"expected EvalError: {src}")


def check_single(opp, n):
    rounds = opp.shape[0]
    met = set()
    for r in range(rounds):
        playing = []
        for t in range(n):
            o = int(opp[r, t])
            if o == 0:
                continue
            playing.append(t + 1)
            # venue antisymmetry: opponent's entry points back
            assert int(opp[r, abs(o) - 1]) == -(t + 1) if o > 0 \
                else int(opp[r, abs(o) - 1]) == (t + 1)
            if o > 0:
                met.add(tuple(sorted((t + 1, o))))
        assert len(playing) == len(set(playing))
    assert met == set(combinations(range(1, n + 1), 2)), (n, met)


def breaks_of(opp, n):
    total = 0
    for t in range(n):
        seq = []
        for r in range(opp.shape[0]):
            o = opp[r, t]
            if o > 0:
                seq.append(1)
            elif o < 0:
                seq.append(-1)
        total += sum(1 for x, y in zip(seq, seq[1:]) if x == y)
    return total


for n in (4, 6, 8, 10):
    opp, info = run(f"[opp, info] = roundrobin({n});")
    assert opp.shape == (n - 1, n)
    check_single(opp, n)
    # theoretical minimum n-2 breaks is achieved and certified
    assert breaks_of(opp, n) == n - 2, (n, breaks_of(opp, n))
    assert info["breaks"][0, 0] == n - 2
    assert info["minBreaks"][0, 0] == n - 2
    homes = list(info["homeCounts"][0])
    assert all(abs(h - (n - 1) / 2) <= 0.5 for h in homes)
# Odd field: one bye per round, each team rests once, pairs once.
opp, info = run("[opp, info] = roundrobin(5);")
assert opp.shape == (5, 5)
check_single(opp, 5)
for t in range(5):
    assert sum(1 for r in range(5) if opp[r, t] == 0) == 1
# Double leg mirrors venues: second half is -transpose pairing.
opp, info = run("[opp, info] = roundrobin(6, 1);")
assert opp.shape == (10, 6)
check_single(opp[:5], 6)
for r in range(5):
    for t in range(6):
        assert opp[5 + r, t] == -opp[r, t]
assert list(info["homeCounts"][0]) == [5.0] * 6
assert breaks_of(opp, 6) == info["breaks"][0, 0]
expect_error("[opp, info] = roundrobin(1);")
expect_error("[opp, info] = roundrobin(6, 2);")
expect_error("[opp, info] = roundrobin(6.5);")
print("phase 850 roundrobin: all tests passed")
