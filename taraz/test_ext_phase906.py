#!/usr/bin/env python3
"""Phase 906 tests: segtree.  Hand-worked example; random fixed
operation stream against a plain numpy array oracle."""
import numpy as np

from mr import run_source, EvalError


def run(src):
    env = run_source(src).env
    return env["answers"], env["info"].data[0][0]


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

# [1 2 3 4], add 10 to positions 2..3 -> [1 12 13 4]:
# sum = 30, min = 1.
answers, info = run(
    "[answers, info] = segtree([1 2 3 4], "
    "[1 2 3 10; 2 1 4 0; 3 1 4 0]);")
assert row_of(answers) == [30, 1]
assert row_of(info["final"]) == [1, 12, 13, 4]
assert row_of(info["kinds"]) == [2, 3]
assert field(info, "nQueries") == 2
# Overlapping lazy tags: add 5 to all, then -3 to first half.
# [1 2 3 4] -> [6 7 8 9] -> [3 4 8 9]; sum 24, min of [3..4] = 8.
answers, info = run(
    "[answers, info] = segtree([1 2 3 4], "
    "[1 1 4 5; 1 1 2 -3; 2 1 4 0; 3 3 4 0; 2 2 3 0]);")
assert row_of(answers) == [24, 8, 12]
assert row_of(info["final"]) == [3, 4, 8, 9]
# Single element.
answers, info = run(
    "[answers, info] = segtree([7], [1 1 1 -2; 2 1 1 0; 3 1 1 0]);")
assert row_of(answers) == [5, 5]
# Oracle: fixed-seed operation stream vs numpy slicing.
rng = np.random.default_rng(5)
n = 60
x = rng.integers(-9, 10, size=n).astype(float)
ops = []
expected = []
work = x.copy()
for _ in range(200):
    kind = int(rng.integers(1, 4))
    lo = int(rng.integers(1, n + 1))
    hi = int(rng.integers(lo, n + 1))
    v = int(rng.integers(-5, 6))
    ops.append([kind, lo, hi, v if kind == 1 else 0])
    if kind == 1:
        work[lo - 1:hi] += v
    elif kind == 2:
        expected.append(float(work[lo - 1:hi].sum()))
    else:
        expected.append(float(work[lo - 1:hi].min()))
ops_src = "; ".join(" ".join(map(str, o)) for o in ops)
src = ("[answers, info] = segtree([%s], [%s]);"
       % (" ".join(str(int(v)) for v in x), ops_src))
answers, info = run(src)
assert row_of(answers) == expected
assert row_of(info["final"]) == [float(v) for v in work]
expect_error("[answers, info] = segtree([1 2], [4 1 2 0]);")
expect_error("[answers, info] = segtree([1 2], [2 1 3 0]);")
expect_error("[answers, info] = segtree([1 2], [2 2 1 0]);")
expect_error("[answers, info] = segtree([], [2 1 1 0]);")
print("phase 906 segtree: all tests passed")
