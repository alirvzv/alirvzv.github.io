#!/usr/bin/env python3
"""Phase 910 tests: pairingheap.  Hand example; random fixed
stream against a sorted-list oracle with decrease-key applied."""
import numpy as np

from mr import run_source, EvalError


def run(src):
    env = run_source(src).env
    return env["extracted"], env["info"].data[0][0]


def field(info, name):
    return float(info[name][0, 0].real)


def row_of(arr):
    return [float(v) for v in arr[0]] if arr.size else []


def expect_error(src):
    try:
        run_source(src)
    except EvalError:
        return
    raise AssertionError(f"expected EvalError: {src}")

# keys [5 3 8 1 9 2], decrease id5 (9 -> 0): order 0,1,2,3,5,8.
extracted, info = run(
    "[extracted, info] = pairingheap([5 3 8 1 9 2], [5 0], 3);")
assert row_of(extracted) == [0, 1, 2]
assert row_of(info["remaining"]) == [3, 5, 8]
assert field(info, "size") == 3
assert field(info, "melds") >= 5
# No decreases: plain heap sort of the whole array.
extracted, info = run(
    "[extracted, info] = pairingheap([4 1 3 1 2], [], 5);")
assert row_of(extracted) == [1, 1, 2, 3, 4]
assert row_of(info["remaining"]) == []
assert field(info, "size") == 0
# Zero extracts.
extracted, info = run(
    "[extracted, info] = pairingheap([2 1], [], 0);")
assert row_of(extracted) == []
assert row_of(info["remaining"]) == [1, 2]
# Decrease the current minimum further, and a non-minimum twice.
extracted, info = run(
    "[extracted, info] = pairingheap([10 20 30], "
    "[3 25; 3 5; 1 1], 3);")
assert row_of(extracted) == [1, 5, 20]
# Oracle: apply decreases to a list, sort, split.
rng = np.random.default_rng(6)
keys = rng.integers(0, 500, size=200).astype(float)
work = keys.copy()
decreases = []
for _ in range(40):
    ident = int(rng.integers(1, 201))
    new_key = float(work[ident - 1] - rng.integers(1, 50))
    decreases.append([ident, int(new_key)])
    work[ident - 1] = new_key
ordered = sorted(work)
dec_src = "; ".join("%d %d" % tuple(d) for d in decreases)
src = ("[extracted, info] = pairingheap([%s], [%s], 120);"
       % (" ".join(str(int(k)) for k in keys), dec_src))
extracted, info = run(src)
assert row_of(extracted) == ordered[:120]
assert row_of(info["remaining"]) == ordered[120:]
expect_error(
    "[extracted, info] = pairingheap([5 3], [1 9], 1);")
expect_error(
    "[extracted, info] = pairingheap([5 3], [7 0], 1);")
expect_error(
    "[extracted, info] = pairingheap([5 3], [], 3);")
print("phase 910 pairingheap: all tests passed")
