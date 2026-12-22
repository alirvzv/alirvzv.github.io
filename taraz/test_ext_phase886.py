#!/usr/bin/env python3
"""Phase 886 tests: threadpoolmap.  Hand-computed elementwise
values and balanced chunk sizes."""
import math

from mr import run_source, EvalError


def run(src):
    env = run_source(src).env
    return env["y"], env["info"].data[0][0]


def row(info, name):
    return [float(v) for v in info[name][0]]


def expect_error(src):
    try:
        run_source(src)
    except EvalError:
        return
    raise AssertionError(f"expected EvalError: {src}")

# Squares of 1..4 on 2 workers: chunks [1 2] and [3 4].
y, info = run("[y, info] = threadpoolmap([1 2 3 4], 2, 'square');")
assert [float(v) for v in y[0]] == [1, 4, 9, 16]
assert row(info, "chunkSizes") == [2, 2]
assert row(info, "workerOf") == [1, 1, 2, 2]
assert float(info["chunksUsed"][0, 0]) == 2
# Five elements on two workers: balanced sizes 3 and 2.
y, info = run("[y, info] = threadpoolmap([1 2 3 4 5], 2);")
assert [float(v) for v in y[0]] == [1, 4, 9, 16, 25]
assert row(info, "chunkSizes") == [3, 2]
assert row(info, "workerOf") == [1, 1, 1, 2, 2]
# More workers than elements: one chunk per element.
y, info = run("[y, info] = threadpoolmap([4 9 16], 8, 'sqrt');")
assert [float(v) for v in y[0]] == [2, 3, 4]
assert float(info["chunksUsed"][0, 0]) == 3
assert row(info, "chunkSizes") == [1, 1, 1]
# Column shape is preserved; reciprocal by hand.
y, info = run("[y, info] = threadpoolmap([2; 4], 2, 'reciprocal');")
assert y.shape == (2, 1)
assert float(y[0, 0]) == 0.5 and float(y[1, 0]) == 0.25
# sin against the math module reference.
y, info = run("[y, info] = threadpoolmap([0 1], 1, 'sin');")
assert abs(float(y[0, 1]) - math.sin(1)) < 1e-15
expect_error("[y, info] = threadpoolmap([-1 4], 2, 'sqrt');")
expect_error("[y, info] = threadpoolmap([1 2], 0);")
expect_error("[y, info] = threadpoolmap([1 2], 2, 'bogus');")
expect_error("[y, info] = threadpoolmap([0 1], 2, 'reciprocal');")
print("phase 886 threadpoolmap: all tests passed")
