#!/usr/bin/env python3
"""Phase 915 tests: fenwick2d.  Hand-built tree for [1 2; 3 4];
random fixed matrix against direct numpy slicing oracle."""
import numpy as np

from mr import run_source, EvalError


def run(src):
    env = run_source(src).env
    return env["sums"], env["info"].data[0][0]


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

# A = [1 2; 3 4]: tree[1][1]=1, tree[1][2]=1+2=3,
# tree[2][1]=1+3=4, tree[2][2]=10.
# Rectangles: whole = 10, right column = 6, bottom-left = 3.
sums, info = run(
    "[sums, info] = fenwick2d([1 2; 3 4], "
    "[1 1 2 2; 1 2 2 2; 2 1 2 1]);")
assert row_of(sums) == [10, 6, 3]
tree = [[float(v) for v in r] for r in info["tree"]]
assert tree == [[1, 3], [4, 10]]
assert field(info, "total") == 10
assert field(info, "rows") == 2
assert field(info, "cols") == 2
# Single cell and single row/column shapes.
sums, info = run("[sums, info] = fenwick2d([7], [1 1 1 1]);")
assert row_of(sums) == [7]
sums, info = run(
    "[sums, info] = fenwick2d([1 2 3 4], [1 2 1 3; 1 1 1 4]);")
assert row_of(sums) == [5, 10]
# Negative values.
sums, info = run(
    "[sums, info] = fenwick2d([5 -1; -2 3], [1 1 2 2; 2 2 2 2]);")
assert row_of(sums) == [5, 3]
# Oracle: fixed random matrix, random rectangles vs slicing.
rng = np.random.default_rng(15)
A = rng.integers(-9, 10, size=(12, 9))
rects = []
expected = []
for _ in range(60):
    r1 = int(rng.integers(1, 13))
    r2 = int(rng.integers(r1, 13))
    c1 = int(rng.integers(1, 10))
    c2 = int(rng.integers(c1, 10))
    rects.append([r1, c1, r2, c2])
    expected.append(float(A[r1 - 1:r2, c1 - 1:c2].sum()))
A_src = "; ".join(" ".join(str(int(v)) for v in row) for row in A)
rects_src = "; ".join(" ".join(map(str, r)) for r in rects)
sums, info = run("[sums, info] = fenwick2d([%s], [%s]);"
                 % (A_src, rects_src))
assert row_of(sums) == expected
assert field(info, "total") == float(A.sum())
expect_error("[sums, info] = fenwick2d([1 2; 3 4], [1 1 3 2]);")
expect_error("[sums, info] = fenwick2d([1 2; 3 4], [2 1 1 2]);")
expect_error("[sums, info] = fenwick2d([], [1 1 1 1]);")
print("phase 915 fenwick2d: all tests passed")
