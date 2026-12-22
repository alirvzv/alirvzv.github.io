#!/usr/bin/env python3
"""Phase 854 tests: draftopt. Optima checked by brute force."""
from itertools import combinations

from mr import run_source, EvalError


def run(src, var="picks"):
    env = run_source(src).env
    return env[var], env["info"].data[0][0]


def expect_error(src):
    try:
        run_source(src)
    except EvalError:
        return
    raise AssertionError(f"expected EvalError: {src}")


def brute(values, costs, budget, roster, positions=None,
          max_per=None):
    best = None
    for combo in combinations(range(len(values)), roster):
        if sum(costs[i] for i in combo) > budget:
            continue
        if positions and max_per:
            counts = {}
            for i in combo:
                counts[positions[i]] = counts.get(positions[i], 0) + 1
            if max(counts.values()) > max_per:
                continue
        val = sum(values[i] for i in combo)
        if best is None or val > best[0]:
            best = (val, combo)
    return best


values = [30, 25, 22, 18, 15, 12]
costs = [50, 40, 35, 30, 20, 15]
picks, info = run("[picks, info] = draftopt([30 25 22 18 15 12], "
                  "[50 40 35 30 20 15], 100, 3);")
best = brute(values, costs, 100, 3)
assert info["totalValue"][0, 0] == best[0]
assert tuple(int(p) - 1 for p in picks[0]) == best[1]
assert info["totalCost"][0, 0] <= 100
assert info["optimalityGap"][0, 0] >= 0
# Greedy trap: value/cost greedy takes the cheap pair and misses
# the star.  Values [100 51 51], costs [100 51 51], budget 102,
# roster 2: optimum 51+51=102 (greedy also) -- use roster 1:
# greedy ratio picks 51/51=1.0 over 100/100=1.0 tie; instead
# values [100 60 60], costs [99 50 50], budget 100, roster 2:
# optimum 60+60=120, greedy ratio 60/50 first then 60/50 = 120.
# True trap: [90 55 55] costs [60 40 40] budget 80 roster 2:
# optimum 110; greedy ratio 55/40=1.375 > 90/60=1.5? no.
# values [100 59 59], costs [51 50 50], budget 100, roster 2:
# optimum 118 (59+59); greedy ratio: 100/51=1.96 first, then
# nothing fits with 49 left except none -> greedy incomplete.
picks, info = run("[picks, info] = draftopt([100 59 59], "
                  "[51 50 50], 100, 2);")
assert list(picks[0]) == [2, 3]
assert info["totalValue"][0, 0] == 118
# Position cap: at most 1 per position forces diversity.
values = [50, 49, 48, 10, 10, 10]
costs = [10] * 6
positions = [1, 1, 1, 2, 3, 4]
picks, info = run("[picks, info] = draftopt([50 49 48 10 10 10], "
                  "[10 10 10 10 10 10], 30, 3, [1 1 1 2 3 4], 1);")
best = brute(values, costs, 30, 3, positions, 1)
assert info["totalValue"][0, 0] == best[0] == 70
assert list(picks[0]) == [1, 4, 5]
# Without the cap the top three all come from position 1.
picks, info = run("[picks, info] = draftopt([50 49 48 10 10 10], "
                  "[10 10 10 10 10 10], 30, 3);")
assert list(picks[0]) == [1, 2, 3]
assert info["totalValue"][0, 0] == 147
# Random small case vs brute force (fixed data).
values = [17, 29, 8, 41, 23, 35, 12, 27, 31, 19]
costs = [9, 14, 5, 22, 11, 18, 7, 13, 16, 10]
vsrc = "[" + " ".join(map(str, values)) + "]"
csrc = "[" + " ".join(map(str, costs)) + "]"
picks, info = run(f"[picks, info] = draftopt({vsrc}, {csrc}, 45, 4);")
best = brute(values, costs, 45, 4)
assert info["totalValue"][0, 0] == best[0]
assert sum(values[int(p) - 1] for p in picks[0]) == best[0]
expect_error("[picks, info] = draftopt([10 9], [50 50], 60, 2);")
expect_error("[picks, info] = draftopt([10 9], [5 5], 60, 3);")
expect_error("[picks, info] = draftopt([10 9], [5.5 5], 60, 1);")
print("phase 854 draftopt: all tests passed")
