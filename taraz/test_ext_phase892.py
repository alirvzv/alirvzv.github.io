#!/usr/bin/env python3
"""Phase 892 tests: parallelsort.  Hand-counted merge
comparisons; sortedness against Python's own sort."""
import random

from mr import run_source, EvalError


def run(src):
    env = run_source(src).env
    return env["sorted"], env["info"].data[0][0]


def row(info, name):
    return [float(v) for v in info[name][0]]


def expect_error(src):
    try:
        run_source(src)
    except EvalError:
        return
    raise AssertionError(f"expected EvalError: {src}")

# Chunks [5 2 4]->[2 4 5] and [1 3]->[1 3]; merge compares
# 2v1, 2v3, 4v3 then appends: exactly 3 comparisons.
s, info = run("[sorted, info] = parallelsort([5 2 4 1 3], 2);")
assert [float(v) for v in s[0]] == [1, 2, 3, 4, 5]
assert row(info, "chunkSizes") == [3, 2]
assert float(info["levels"][0, 0]) == 1
assert float(info["mergeComparisons"][0, 0]) == 3
# Descending 8 on 4 workers: level1 merges cost 2+2, level2
# merge [5 6 7 8] with [1 2 3 4] costs 4; total 8, levels 2.
s, info = run("[sorted, info] = parallelsort([8 7 6 5 4 3 2 1], 4);")
assert [float(v) for v in s[0]] == [1, 2, 3, 4, 5, 6, 7, 8]
assert float(info["levels"][0, 0]) == 2
assert float(info["mergeComparisons"][0, 0]) == 8
# Duplicates and negatives keep multiplicity.
s, info = run("[sorted, info] = parallelsort([3 -1 3 0 -1], 3);")
assert [float(v) for v in s[0]] == [-1, -1, 0, 3, 3]
# Fixed-seed random vector against Python sorted().
rng = random.Random(42)
data = [rng.randint(-50, 50) for _ in range(200)]
literal = "[" + " ".join(str(v) for v in data) + "]"
s, info = run(f"[sorted, info] = parallelsort({literal}, 7);")
assert [float(v) for v in s[0]] == [float(v) for v in sorted(data)]
assert float(info["levels"][0, 0]) == 3
# One worker: no merge at all.
s, info = run("[sorted, info] = parallelsort([2 1], 1);")
assert [float(v) for v in s[0]] == [1, 2]
assert float(info["mergeComparisons"][0, 0]) == 0
assert float(info["levels"][0, 0]) == 0
expect_error("[sorted, info] = parallelsort([1 2], 0);")
expect_error("[sorted, info] = parallelsort([1 Inf], 2);")
print("phase 892 parallelsort: all tests passed")
