#!/usr/bin/env python3
"""Phase 913 tests: cuckoohash.  Hand-traced kicks; membership
and the two-home invariant against a set oracle; forced rehash."""
import math

import numpy as np

from mr import run_source, EvalError


def run(src):
    env = run_source(src).env
    return env["found"], env["info"].data[0][0]


def field(info, name):
    return float(info[name][0, 0].real)


def row_of(arr):
    return [float(v) for v in arr[0]]


def expect_error(src):
    try:
        run_source(src)
    except EvalError:
        return
    raise AssertionError(f"expected EvalError: {src}")

# m=8: h1 = key mod 8, h2 = (key div 8) mod 8.
# Insert 1 -> T1[1].  Insert 9 (h1=1) kicks 1 to T2[h2(1)=0].
# Insert 17 (h1=1) kicks 9 to T2[h2(9)=1].  Kicks = 2.
found, info = run("[found, info] = cuckoohash([1 9 17], [9 2 17], 8);")
t1, t2 = row_of(info["table1"]), row_of(info["table2"])
assert t1[1] == 17
assert all(math.isnan(v) for i, v in enumerate(t1) if i != 1)
assert t2[0] == 1 and t2[1] == 9
assert row_of(found) == [1, 0, 1]
assert field(info, "kicks") == 2
assert field(info, "rehashes") == 0
assert field(info, "capacity") == 8
assert field(info, "loadFactor") == 3 / 16
# Duplicates stored once.
found, info = run("[found, info] = cuckoohash([5 5 5], [5 6], 8);")
assert field(info, "nKeys") == 1
assert field(info, "nDuplicates") == 2
assert row_of(found) == [1, 0]
# Forced rehash: capacity 2 cannot hold keys 0..7 (8 keys, 4
# slots); the table must grow and still answer exactly.
found, info = run(
    "[found, info] = cuckoohash([0 1 2 3 4 5 6 7], [7 8 0], 2);")
assert row_of(found) == [1, 0, 1]
assert field(info, "rehashes") >= 1
assert field(info, "capacity") >= 4
# Oracle: fixed random keys; every stored key sits in one of its
# two homes, membership exact.
rng = np.random.default_rng(8)
keys = rng.integers(0, 1000000, size=400)
queries = rng.integers(0, 1000000, size=200)
src = ("[found, info] = cuckoohash([%s], [%s]);"
       % (" ".join(map(str, keys)), " ".join(map(str, queries))))
found, info = run(src)
key_set = set(int(k) for k in keys)
assert row_of(found) == [1.0 if int(q) in key_set else 0.0
                         for q in queries]
m = int(field(info, "capacity"))
stored = []
for t_idx, name in enumerate(("table1", "table2")):
    for slot, value in enumerate(row_of(info[name])):
        if math.isnan(value):
            continue
        key = int(value)
        home = key % m if t_idx == 0 else (key // m) % m
        assert slot == home, (name, slot, key)
        stored.append(key)
assert sorted(stored) == sorted(key_set)
expect_error("[found, info] = cuckoohash([-1 2], [1], 8);")
expect_error("[found, info] = cuckoohash([1.5], [1], 8);")
expect_error("[found, info] = cuckoohash([], [1], 8);")
print("phase 913 cuckoohash: all tests passed")
