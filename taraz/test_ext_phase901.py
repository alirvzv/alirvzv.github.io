#!/usr/bin/env python3
"""Phase 901 tests: bplustree.  Hand-traced splits for order 3;
larger case checked against sorted()/set() as independent oracle."""
from mr import run_source, EvalError


def run(src):
    env = run_source(src).env
    return env["found"], env["info"].data[0][0]


def field(info, name):
    return float(info[name][0, 0].real)


def row(info, name):
    return [float(v) for v in info[name][0]]


def expect_error(src):
    try:
        run_source(src)
    except EvalError:
        return
    raise AssertionError(f"expected EvalError: {src}")

# Order 3 (max 3 keys per node): inserting 10, 20, 30, 40 makes
# the leaf overflow at 4 keys; it splits into [10 20] and [30 40]
# under a new root with separator 30.
found, info = run(
    "[found, info] = bplustree([10 20 30 40], [10 25 40], 3);")
assert row(info, "sorted") == [10, 20, 30, 40]
assert [float(v) for v in found[0]] == [1, 0, 1]
assert field(info, "height") == 2
assert field(info, "leaves") == 2
assert field(info, "nodes") == 3
assert field(info, "nKeys") == 4
assert field(info, "nDuplicates") == 0
# Insert 50 fits in [30 40 50]; insert 60 overflows it into
# [30 40] and [50 60]; root becomes [30 50], height 2, 3 leaves.
found, info = run(
    "[found, info] = bplustree([10 20 30 40 50 60], [60 35], 3);")
assert row(info, "sorted") == [10, 20, 30, 40, 50, 60]
assert [float(v) for v in found[0]] == [1, 0]
assert field(info, "height") == 2
assert field(info, "leaves") == 3
assert field(info, "nodes") == 4
assert field(info, "minKey") == 10
assert field(info, "maxKey") == 60
# Duplicates are refused and counted.
found, info = run("[found, info] = bplustree([7 7 7 1], [7 2], 4);")
assert row(info, "sorted") == [1, 7]
assert field(info, "nKeys") == 2
assert field(info, "nDuplicates") == 2
assert [float(v) for v in found[0]] == [1, 0]
# Larger deterministic case against the sorted/set oracle: keys are
# a fixed permutation of 1..200 (37 is coprime to 200).
keys = [(i * 37) % 200 + 1 for i in range(200)]
assert sorted(keys) == list(range(1, 201))
src = ("[found, info] = bplustree([%s], [1 100 200 201 0], 4);"
       % " ".join(map(str, keys)))
found, info = run(src)
assert row(info, "sorted") == list(range(1, 201))
assert [float(x) for x in found[0]] == [1, 1, 1, 0, 0]
# Order 4: each leaf holds 2..4 keys, so 200 keys need 50..100
# leaves.  Height 3 holds at most 5*5=25 leaves (100 keys) and
# height 6 needs at least 2*3^4=162 leaves (324 keys), so the
# height is 4 or 5; nodes = leaves + internal.
assert 50 <= field(info, "leaves") <= 100
assert field(info, "height") in (4, 5)
assert field(info, "nodes") > field(info, "leaves")
expect_error("[found, info] = bplustree([1 2], [1], 1);")
expect_error("[found, info] = bplustree([], [1]);")
expect_error("[found, info] = bplustree([1 2]);")
print("phase 901 bplustree: all tests passed")
