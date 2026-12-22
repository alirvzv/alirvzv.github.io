#!/usr/bin/env python3
"""Phase 893 tests: parallelreduce.  Hand-computed partials and
tree levels."""
from mr import run_source, EvalError


def run(src):
    env = run_source(src).env
    return env["total"], env["info"].data[0][0]


def row(info, name):
    return [float(v) for v in info[name][0]]


def expect_error(src):
    try:
        run_source(src)
    except EvalError:
        return
    raise AssertionError(f"expected EvalError: {src}")

# 1..8 on 4 workers: partials 1+2, 3+4, 5+6, 7+8; tree
# [3 7 11 15] -> [10 26] -> 36.
total, info = run("[total, info] = parallelreduce(1:8, 4, 'sum');")
assert float(total[0, 0]) == 36
assert row(info, "partials") == [3, 7, 11, 15]
assert float(info["levels"][0, 0]) == 2
assert float(info["operations"][0, 0]) == 7
assert float(info["spanSteps"][0, 0]) == 3
levels = info["levelValues"]
assert [float(levels[1, 0]), float(levels[1, 1])] == [10, 26]
assert float(levels[2, 0]) == 36
# Max and min partials by hand.
total, info = run("[total, info] = parallelreduce([3 9 1 7], 2, 'max');")
assert float(total[0, 0]) == 9
assert row(info, "partials") == [9, 7]
total, info = run("[total, info] = parallelreduce([3 9 1 7], 2, 'min');")
assert float(total[0, 0]) == 1
assert row(info, "partials") == [3, 1]
# Product with an odd partial count carrying over:
# chunks [2 3]=6, [4]=4 on 2 workers -> 24.
total, info = run("[total, info] = parallelreduce([2 3 4], 2, 'prod');")
assert float(total[0, 0]) == 24
assert row(info, "partials") == [6, 4]
# Three partials: [1+2, 3+4, 5] -> [10, 5] -> 15, levels 2.
total, info = run("[total, info] = parallelreduce(1:5, 3);")
assert float(total[0, 0]) == 15
assert row(info, "partials") == [3, 7, 5]
assert float(info["levels"][0, 0]) == 2
assert float(info["operations"][0, 0]) == 4
# Single element: no operations, no levels.
total, info = run("[total, info] = parallelreduce([42], 4);")
assert float(total[0, 0]) == 42
assert float(info["operations"][0, 0]) == 0
assert float(info["levels"][0, 0]) == 0
expect_error("[total, info] = parallelreduce([1 2], 2, 'mean');")
expect_error("[total, info] = parallelreduce([1 2], 0);")
print("phase 893 parallelreduce: all tests passed")
