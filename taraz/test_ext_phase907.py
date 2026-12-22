#!/usr/bin/env python3
"""Phase 907 tests: persistentunionfind.  Hand-traced versions;
random fixed stream against a naive per-version DSU oracle."""
import numpy as np

from mr import run_source, EvalError


def run(src):
    env = run_source(src).env
    return env["connected"], env["info"].data[0][0]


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

# n=5; unions 1-2, 3-4, 2-3.  Components: 5,4,3,2.
# 1-2 connected only from version 1; 1-4 only from version 3;
# 5 stays alone.
connected, info = run(
    "[connected, info] = persistentunionfind(5, "
    "[1 2; 3 4; 2 3], [0 1 2; 1 1 2; 2 1 4; 3 1 4; 3 1 5; 0 5 5]);")
assert row_of(connected) == [0, 1, 0, 1, 0, 1]
assert row_of(info["components"]) == [5, 4, 3, 2]
assert field(info, "nVersions") == 4
# Redundant union still creates a version, components unchanged.
connected, info = run(
    "[connected, info] = persistentunionfind(3, "
    "[1 2; 1 2; 2 3], [1 1 3; 3 1 3]);")
assert row_of(connected) == [0, 1]
assert row_of(info["components"]) == [3, 2, 2, 1]
# Oracle: naive DSU rebuilt per version from scratch.
rng = np.random.default_rng(9)
n, m = 40, 60
unions = rng.integers(1, n + 1, size=(m, 2))
queries = []
for _ in range(80):
    queries.append([int(rng.integers(0, m + 1)),
                    int(rng.integers(1, n + 1)),
                    int(rng.integers(1, n + 1))])

def naive_connected(version, a, b):
    parent = list(range(n))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for i in range(version):
        ra, rb = find(unions[i][0] - 1), find(unions[i][1] - 1)
        if ra != rb:
            parent[ra] = rb
    return 1.0 if find(a - 1) == find(b - 1) else 0.0

expected = [naive_connected(v, a, b) for v, a, b in queries]
unions_src = "; ".join("%d %d" % tuple(r) for r in unions)
queries_src = "; ".join("%d %d %d" % tuple(r) for r in queries)
src = ("[connected, info] = persistentunionfind(%d, [%s], [%s]);"
       % (n, unions_src, queries_src))
connected, info = run(src)
assert row_of(connected) == expected
assert len(row_of(info["components"])) == m + 1
expect_error(
    "[connected, info] = persistentunionfind(5, [1 6], [0 1 2]);")
expect_error(
    "[connected, info] = persistentunionfind(5, [1 2], [2 1 2]);")
expect_error(
    "[connected, info] = persistentunionfind(0, [1 2], [0 1 2]);")
print("phase 907 persistentunionfind: all tests passed")
