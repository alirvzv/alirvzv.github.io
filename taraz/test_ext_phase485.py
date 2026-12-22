#!/usr/bin/env python3
"""Phase 485 tests: airlinesched vs independent pairing enumeration
plus brute-force set partition over subsets."""
import itertools
import random

from mr import run_source, EvalError


def val(src, var):
    return run_source(src).env[var]


def num(src, var="x"):
    return float(val(src, var)[0, 0])


def expect_error(src):
    try:
        run_source(src)
    except EvalError:
        return
    raise AssertionError(f"expected EvalError: {src}")


def brute(flights, base, max_duty, min_c, max_c):
    nF = len(flights)
    pairings = []

    def rec(seq):
        last = seq[-1]
        if flights[last][3] - flights[seq[0]][2] > max_duty:
            return
        if flights[last][1] == base:
            pairings.append(tuple(seq))
            return
        for g in range(nF):
            if g in seq or flights[g][0] != flights[last][1]:
                continue
            connect = flights[g][2] - flights[last][3]
            if min_c <= connect <= max_c:
                rec(seq + [g])

    for f in range(nF):
        if flights[f][0] == base:
            rec([f])
    best = float("inf")
    for r in range(len(pairings) + 1):
        for combo in itertools.combinations(pairings, r):
            covered = [f for seq in combo for f in seq]
            if sorted(covered) == list(range(nF)):
                best = min(best, sum(
                    flights[s[-1]][3] - flights[s[0]][2]
                    for s in combo))
    return best, len(pairings)


def mstr(m):
    return "[" + "; ".join(" ".join(str(x) for x in row) for row in m) + "]"


# Hand case: two spokes, pairings {1,2} duty 3 and {3,4} duty 2.5.
src = ("[pr, info] = airlinesched([1 2 8 9; 2 1 10 11; 1 3 8 9; "
       "3 1 9.5 10.5], 1, 12, 0.5); ")
assert num(src + "x = info.cost;") == 5.5
assert num(src + "x = info.nCrews;") == 2
assert bool(val(src + "x = info.optimal;", "x")[0, 0]) is True
# Infeasible: outbound with no return.
src = "[pr, info] = airlinesched([1 2 8 9], 1, 12, 0.5); "
assert bool(val(src + "x = info.feasible;", "x")[0, 0]) is False
# minConnect bites: return departs 20 min after arrival; with
# minConnect 0.5 infeasible, with 0.25 feasible duty 2.
src = "[pr, info] = airlinesched([1 2 8 9; 2 1 9.33 10], 1, 12, 0.5); "
assert bool(val(src + "x = info.feasible;", "x")[0, 0]) is False
src = "[pr, info] = airlinesched([1 2 8 9; 2 1 9.33 10], 1, 12, 0.25); "
assert num(src + "x = info.cost;") == 2
rng = random.Random(485)
for trial in range(8):
    # Spoke network base=1, stations 2..4, out-and-back flights at
    # staggered times plus a few inter-spoke legs.
    flights = []
    for st in (2, 3, 4):
        for wave in range(2):
            dep = 6 + 4 * wave + rng.choice([0, 0.5, 1])
            dur = rng.choice([1, 1.5, 2])
            flights.append([1, st, dep, dep + dur])
            rdep = dep + dur + rng.choice([0.5, 1, 2])
            flights.append([st, 1, rdep, rdep + dur])
    for _ in range(3):
        a, b = rng.sample([2, 3, 4], 2)
        dep = rng.choice([8, 10, 12, 14])
        flights.append([a, b, dep, dep + 1])
    rng.shuffle(flights)
    base, max_duty, min_c, max_c = 1, 10, 0.5, 4
    src = (f"[pr, info] = airlinesched({mstr(flights)}, {base}, "
           f"{max_duty}, {min_c}, {max_c}); ")
    want, n_pair = brute(flights, base, max_duty, min_c, max_c)
    assert num(src + "x = info.nPairings;") == n_pair, trial
    feasible = bool(val(src + "x = info.feasible;", "x")[0, 0])
    if want == float("inf"):
        assert not feasible, trial
        continue
    assert feasible
    assert abs(num(src + "x = info.cost;") - want) < 1e-9, \
        (trial, want)
    pr = val(src + "x = pr;", "x")
    covered = sorted(int(x) - 1 for row in pr for x in row if x > 0)
    assert covered == list(range(len(flights)))
    for row in pr:  # each pairing starts/ends at base, connects
        seq = [int(x) - 1 for x in row if x > 0]
        assert flights[seq[0]][0] == base
        assert flights[seq[-1]][1] == base
        for f, g in zip(seq, seq[1:]):
            assert flights[f][1] == flights[g][0]
            assert min_c - 1e-9 <= flights[g][2] - flights[f][3] \
                <= max_c + 1e-9
        assert flights[seq[-1]][3] - flights[seq[0]][2] \
            <= max_duty + 1e-9
expect_error("[pr, i] = airlinesched([1 2 9 8], 1, 12);")
expect_error("[pr, i] = airlinesched([1 1 8 9], 1, 12);")
expect_error("[pr, i] = airlinesched([1 2 8 9], 0, 12);")
print("phase 485 airlinesched: all tests passed")
