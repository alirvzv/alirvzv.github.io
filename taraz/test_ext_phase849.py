#!/usr/bin/env python3
"""Phase 849 tests: bracket. Standard seeding by hand."""
from mr import run_source, EvalError


def run(src, var="pairs"):
    env = run_source(src).env
    return env[var], env["info"].data[0][0]


def expect_error(src):
    try:
        run_source(src)
    except EvalError:
        return
    raise AssertionError(f"expected EvalError: {src}")


# 8 teams: seed order 1 8 4 5 2 7 3 6, pairs sum to 9.
pairs, info = run("[pairs, info] = bracket(8);")
assert pairs.tolist() == [[1, 8], [4, 5], [2, 7], [3, 6]]
assert list(info["seedOrder"][0]) == [1, 8, 4, 5, 2, 7, 3, 6]
assert info["size"][0, 0] == 8 and info["rounds"][0, 0] == 3
assert info["byes"].size == 0
# 16 teams: top four seeds in distinct quarters, pairs sum to 17.
pairs, info = run("[pairs, info] = bracket(16);")
assert all(x + y == 17 for x, y in pairs.tolist())
quarters = [set(pairs[2 * k:2 * k + 2].ravel().tolist())
            for k in range(4)]
for seed in (1, 2, 3, 4):
    assert sum(seed in q for q in quarters) == 1
# 6 teams: size 8, byes for seeds 1 and 2.
pairs, info = run("[pairs, info] = bracket(6);")
assert pairs.tolist() == [[1, 0], [4, 5], [2, 0], [3, 6]]
assert list(info["byes"][0]) == [1, 2]
# 5 teams: byes for seeds 1, 2, 3.
pairs, info = run("[pairs, info] = bracket(5);")
assert list(info["byes"][0]) == [1, 2, 3]
# Equal ratings: championship probability ~ 1/8 each (seeded MC).
pairs, info = run("[pairs, info] = bracket(1500*ones(1,8), "
                  "'simulate', 40000, 7);")
champ = list(info["champProb"][0])
assert abs(sum(champ) - 1) < 1e-12
assert all(abs(p - 0.125) < 0.02 for p in champ), champ
fin = list(info["finalistProb"][0])
assert abs(sum(fin) - 2) < 1e-12
assert all(abs(p - 0.25) < 0.03 for p in fin)
# A dominant top seed wins almost always; seed is reproducible.
src = ("[pairs, info] = bracket([2400 1500 1500 1500], "
       "'simulate', 20000, 3);")
_, info1 = run(src)
_, info2 = run(src)
assert info1["champProb"][0, 0] > 0.95
assert list(info1["champProb"][0]) == list(info2["champProb"][0])
# Bye advantage: with equal ratings in a 6-team field, bye seeds
# (one fewer match) out-champion non-bye seeds.
_, info = run("[pairs, info] = bracket(1500*ones(1,6), "
              "'simulate', 40000, 11);")
champ = list(info["champProb"][0])
assert champ[0] > champ[5] and champ[1] > champ[5]
assert abs(champ[0] - 0.25) < 0.02  # two wins needed: (1/2)^2
assert abs(champ[5] - 0.125) < 0.02  # three wins needed
expect_error("[pairs, info] = bracket(1);")
expect_error("[pairs, info] = bracket(8, 'double');")
expect_error("[pairs, info] = bracket([1500 1500], 'simulate', 10);")
print("phase 849 bracket: all tests passed")
