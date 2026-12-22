#!/usr/bin/env python3
"""Phase 905 tests: fenwicktree.  Hand-built tree array for
[3 1 4 1 5]; larger case against numpy cumsum as oracle."""
import numpy as np

from mr import run_source, EvalError


def run(src):
    env = run_source(src).env
    return env["prefix"], env["info"].data[0][0]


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

# x = [3 1 4 1 5]: tree[1]=3, tree[2]=3+1=4, tree[3]=4,
# tree[4]=3+1+4+1=9, tree[5]=5.  Prefixes: 3, 8, 14.
prefix, info = run(
    "[prefix, info] = fenwicktree([3 1 4 1 5], [1 3 5], 8);")
assert row_of(prefix) == [3, 8, 14]
assert row_of(info["tree"]) == [3, 4, 4, 9, 5]
assert field(info, "total") == 14
# Prefix reaches 8 first at index 3 (3,4,8,...).
assert field(info, "indexOfK") == 3
prefix, info = run(
    "[prefix, info] = fenwicktree([3 1 4 1 5], [2 4], 9);")
assert row_of(prefix) == [4, 9]
assert field(info, "indexOfK") == 4
# k beyond the total: indexOfK = 0.  k = total: last index.
prefix, info = run("[prefix, info] = fenwicktree([3 1 4 1 5], [5], 15);")
assert field(info, "indexOfK") == 0
prefix, info = run("[prefix, info] = fenwicktree([3 1 4 1 5], [5], 14);")
assert field(info, "indexOfK") == 5
# Negative values fine for prefix sums, refused for k search.
prefix, info = run("[prefix, info] = fenwicktree([5 -2 3], [1 2 3]);")
assert row_of(prefix) == [5, 3, 6]
assert field(info, "indexOfK") == 0
expect_error("[prefix, info] = fenwicktree([5 -2 3], [1], 4);")
# Oracle: deterministic pseudo-random values vs cumsum, and the
# k-th index vs a linear scan of the cumsum.
rng = np.random.default_rng(11)
x = rng.integers(0, 20, size=300)
queries = list(range(1, 301, 17))
src = ("[prefix, info] = fenwicktree([%s], [%s], 500);"
       % (" ".join(map(str, x)), " ".join(map(str, queries))))
prefix, info = run(src)
cumsum = np.cumsum(x)
assert row_of(prefix) == [float(cumsum[q - 1]) for q in queries]
assert field(info, "total") == float(cumsum[-1])
expected_idx = int(np.argmax(cumsum >= 500)) + 1
assert field(info, "indexOfK") == expected_idx
expect_error("[prefix, info] = fenwicktree([1 2], [3]);")
expect_error("[prefix, info] = fenwicktree([1 2], [0]);")
expect_error("[prefix, info] = fenwicktree([], [1]);")
print("phase 905 fenwicktree: all tests passed")
