#!/usr/bin/env python3
"""Phase 912 tests: robinhoodhash.  Hand-traced swap; membership
and displacement invariant against a set oracle."""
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

# Capacity 8, insert 8 (home 0), 1 (home 1), 16 (home 0):
# 16 probes slot 0 (8, disp 0, no swap), slot 1 (1, disp 0) where
# its own displacement 1 is larger, so it swaps in; displaced 1
# lands in slot 2.  Table [8 16 1 NaN...], displacements 0,1,1.
found, info = run(
    "[found, info] = robinhoodhash([8 1 16], [16 2 8], 8);")
table = row_of(info["table"])
assert table[:3] == [8, 16, 1]
assert all(math.isnan(v) for v in table[3:])
assert row_of(found) == [1, 0, 1]
assert field(info, "maxDisplacement") == 1
assert abs(field(info, "meanDisplacement") - 2 / 3) < 1e-12
assert field(info, "loadFactor") == 3 / 8
# Cluster: 0, 8, 16, 24 all home 0 in capacity 8 -> slots 0..3,
# displacements 0,1,2,3 (no swaps, each traveller is poorer).
found, info = run(
    "[found, info] = robinhoodhash([0 8 16 24], [24 32], 8);")
assert row_of(info["table"])[:4] == [0, 8, 16, 24]
assert field(info, "maxDisplacement") == 3
assert field(info, "meanDisplacement") == 1.5
assert row_of(found) == [1, 0]
# Duplicates stored once.
found, info = run(
    "[found, info] = robinhoodhash([5 5 5], [5 6], 8);")
assert field(info, "nKeys") == 1
assert field(info, "nDuplicates") == 2
assert row_of(found) == [1, 0]
# Negative keys: home is key mod capacity (nonnegative).
found, info = run(
    "[found, info] = robinhoodhash([-1 -9 7], [-9 1], 8);")
assert row_of(found) == [1, 0]
# Oracle: fixed random keys, default capacity; every stored key
# in the table exactly once, membership exact, displacement of
# each key equals its distance from home.
rng = np.random.default_rng(3)
keys = rng.integers(0, 100000, size=500)
queries = rng.integers(0, 100000, size=200)
src = ("[found, info] = robinhoodhash([%s], [%s]);"
       % (" ".join(map(str, keys)), " ".join(map(str, queries))))
found, info = run(src)
key_set = set(int(k) for k in keys)
assert row_of(found) == [1.0 if int(q) in key_set else 0.0
                         for q in queries]
table = row_of(info["table"])
stored = [int(v) for v in table if not math.isnan(v)]
assert sorted(stored) == sorted(key_set)
capacity = int(field(info, "capacity"))
disps = [(slot - (key % capacity)) % capacity
         for slot, key in enumerate(table)
         if not math.isnan(key)]
assert max(disps) == field(info, "maxDisplacement")
assert abs(sum(disps) / len(disps)
           - field(info, "meanDisplacement")) < 1e-12
expect_error("[found, info] = robinhoodhash([1 2 3], [1], 3);")
expect_error("[found, info] = robinhoodhash([1.5], [1], 8);")
expect_error("[found, info] = robinhoodhash([], [1], 8);")
print("phase 912 robinhoodhash: all tests passed")
