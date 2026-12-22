#!/usr/bin/env python3
"""Phase 484 tests: sportssched structure + known minimum breaks
(n-2 for a single round robin, de Werra) + brute orientation for n=4."""
import itertools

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


def check_schedule(opp, n, double):
    R = opp.shape[0]
    halves = 2 if double else 1
    rh = R // halves
    for h in range(halves):
        seen = set()
        for r in range(h * rh, (h + 1) * rh):
            for t in range(n):
                o = int(opp[r, t])
                if o == 0:
                    continue
                assert abs(o) - 1 != t
                # Opponent's entry mirrors with opposite sign.
                assert int(opp[r, abs(o) - 1]) == \
                    (-(t + 1) if o > 0 else t + 1)
                seen.add(tuple(sorted((t, abs(o) - 1))))
        assert len(seen) == n * (n - 1) // 2
    breaks = 0
    for t in range(n):
        venues = [opp[r, t] > 0 for r in range(R) if opp[r, t] != 0]
        breaks += sum(1 for a, b in zip(venues, venues[1:]) if a == b)
    return breaks


for n in (4, 6, 8, 10):
    src = f"[opp, info] = sportssched({n}); "
    opp = val(src + "x = opp;", "x")
    assert opp.shape == (n - 1, n)
    breaks = check_schedule(opp, n, False)
    # Known minimum total breaks for single round robin: n - 2.
    assert breaks == n - 2, (n, breaks)
    assert num(src + "x = info.breaks;") == breaks
    home = val(src + "x = info.homeCounts;", "x").ravel()
    assert all(abs(h - (n - 1 - h)) <= 1 for h in home)
# Brute orientation for n=4 fixtures from the returned schedule:
# minimum breaks over all 2^6 orientations with balanced homes = 2.
opp = val("[opp, info] = sportssched(4); x = opp;", "x")
matches = []
for r in range(3):
    done = set()
    for t in range(4):
        o = abs(int(opp[r, t])) - 1
        if t not in done:
            matches.append((r, t, o))
            done.add(t)
            done.add(o)
best = 99
for bits in itertools.product([0, 1], repeat=len(matches)):
    venue = {}
    for (r, i, j), b in zip(matches, bits):
        venue[(i, r)] = bool(b)
        venue[(j, r)] = not bool(b)
    if any(not (1 <= sum(venue[(t, r)] for r in range(3)) <= 2)
           for t in range(4)):
        continue
    br = sum(1 for t in range(4) for r in range(2)
             if venue[(t, r)] == venue[(t, r + 1)])
    best = min(best, br)
assert best == 2
# Odd teams: byes, each pair once, 5 rounds for 5 teams.
src = "[opp, info] = sportssched(5); "
opp = val(src + "x = opp;", "x")
assert opp.shape == (5, 5)
check_schedule(opp, 5, False)
for r in range(5):
    assert sum(1 for t in range(5) if opp[r, t] == 0) == 1
# Double mirrored: 10 rounds for 6 teams, each pair twice, home
# counts exactly half of 10.
src = "[opp, info] = sportssched(6, 1); "
opp = val(src + "x = opp;", "x")
assert opp.shape == (10, 6)
check_schedule(opp, 6, True)
home = val(src + "x = info.homeCounts;", "x").ravel()
assert all(h == 5 for h in home)
# Second half mirrors first: same opponent, opposite venue.
for r in range(5):
    for t in range(6):
        assert opp[r + 5, t] == -opp[r, t]
expect_error("[opp, i] = sportssched(1);")
expect_error("[opp, i] = sportssched(6, 2);")
print("phase 484 sportssched: all tests passed")
