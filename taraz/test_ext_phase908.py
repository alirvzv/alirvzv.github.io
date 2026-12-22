#!/usr/bin/env python3
"""Phase 908 tests: persistentvector.  Branching versions by
hand; random fixed stream against copied-list oracle, plus the
path-copying node count."""
import numpy as np

from mr import run_source, EvalError


def run(src):
    env = run_source(src).env
    return env["values"], env["info"].data[0][0]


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

# Branching: v1 sets x(2)=99 from v0; v2 sets x(2)=55 also from
# v0, so v1 must still read 99 and v0 still 20.
values, info = run(
    "[values, info] = persistentvector([10 20 30 40], "
    "[0 2 99; 0 2 55], [0 2; 1 2; 2 2; 1 3; 2 1]);")
assert row_of(values) == [20, 99, 55, 30, 10]
assert row_of(info["latest"]) == [10, 55, 30, 40]
assert field(info, "nVersions") == 3
# n=4: trie height 2, each update copies 3 path nodes.
assert field(info, "nodesCreated") == 6
# Chain: each version builds on the previous.
values, info = run(
    "[values, info] = persistentvector([1 2 3], "
    "[0 1 10; 1 2 20; 2 3 30], [3 1; 3 2; 3 3; 1 2; 0 3]);")
assert row_of(values) == [10, 20, 30, 2, 3]
assert row_of(info["latest"]) == [10, 20, 30]
# Oracle: versions as copied python lists.
rng = np.random.default_rng(4)
n, m = 50, 80
x = rng.integers(0, 100, size=n)
updates = []
versions = [list(map(float, x))]
for i in range(1, m + 1):
    base = int(rng.integers(0, i))
    idx = int(rng.integers(1, n + 1))
    val = int(rng.integers(0, 1000))
    updates.append([base, idx, val])
    new = versions[base][:]
    new[idx - 1] = float(val)
    versions.append(new)
queries = [[int(rng.integers(0, m + 1)),
            int(rng.integers(1, n + 1))] for _ in range(100)]
expected = [versions[v][i - 1] for v, i in queries]
updates_src = "; ".join("%d %d %d" % tuple(r) for r in updates)
queries_src = "; ".join("%d %d" % tuple(r) for r in queries)
src = ("[values, info] = persistentvector([%s], [%s], [%s]);"
       % (" ".join(map(str, x)), updates_src, queries_src))
values, info = run(src)
assert row_of(values) == expected
assert row_of(info["latest"]) == versions[-1]
# Sharing proof: 80 updates on n=50 copy at most 7 nodes each
# (height <= 6), far below 80 full copies of 50.
assert field(info, "nodesCreated") <= 80 * 7
expect_error(
    "[values, info] = persistentvector([1 2], [1 1 9], [0 1]);")
expect_error(
    "[values, info] = persistentvector([1 2], [0 3 9], [0 1]);")
expect_error(
    "[values, info] = persistentvector([1 2], [0 1 9], [2 1]);")
print("phase 908 persistentvector: all tests passed")
