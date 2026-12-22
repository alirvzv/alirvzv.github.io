#!/usr/bin/env python3
"""Phase 902 tests: skiplist.  Sorted order and membership against
sorted()/set(); determinism by running the same seed twice."""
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

found, info = run("[found, info] = skiplist([30 10 50 20 40], [20 25 50], 7);")
assert row(info, "sorted") == [10, 20, 30, 40, 50]
assert [float(v) for v in found[0]] == [1, 0, 1]
assert field(info, "nKeys") == 5
assert field(info, "nDuplicates") == 0
levels = row(info, "levels")
assert len(levels) == 5
assert all(1 <= lv <= 32 for lv in levels)
assert field(info, "height") == max(levels)
# Determinism: same seed, same levels and comparisons.
found2, info2 = run(
    "[found, info] = skiplist([30 10 50 20 40], [20 25 50], 7);")
assert row(info2, "levels") == levels
assert row(info2, "comparisons") == row(info, "comparisons")
# Duplicates refused.
found, info = run("[found, info] = skiplist([5 5 5 9], [5 6], 1);")
assert row(info, "sorted") == [5, 9]
assert field(info, "nDuplicates") == 2
assert [float(v) for v in found[0]] == [1, 0]
# Single key: level at least 1, search finds it, comparisons >= 1.
found, info = run("[found, info] = skiplist([42], [42 43], 3);")
assert [float(v) for v in found[0]] == [1, 0]
assert row(info, "comparisons")[0] >= 1
# Larger deterministic case: permutation of 1..500, every query
# answered against the set oracle; express lanes must keep the
# average comparison count well below a linear scan (500/2).
keys = [(i * 197) % 500 + 1 for i in range(500)]  # 197 coprime to 500
assert sorted(keys) == list(range(1, 501))
queries = list(range(0, 502, 7))
src = ("[found, info] = skiplist([%s], [%s], 42);"
       % (" ".join(map(str, keys)), " ".join(map(str, queries))))
found, info = run(src)
assert row(info, "sorted") == list(range(1, 501))
assert [float(x) for x in found[0]] == \
    [1.0 if 1 <= q <= 500 else 0.0 for q in queries]
comps = row(info, "comparisons")
assert sum(comps) / len(comps) < 60
assert field(info, "height") >= 4
expect_error("[found, info] = skiplist([], [1]);")
expect_error("[found, info] = skiplist([1 2], [1], 1.5);")
print("phase 902 skiplist: all tests passed")
