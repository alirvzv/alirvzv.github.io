#!/usr/bin/env python3
"""Phase 747 tests: spark_like. Hand-computed expected values."""
from mr import run_source, EvalError


def val(src, var="x"):
    return run_source(src).env[var]


def expect_error(src):
    try:
        run_source(src)
    except EvalError:
        return
    raise AssertionError(f"expected EvalError: {src}")


# Evens of 1..6 are 2,4,6; x10 -> 20,40,60; sum 120.
src = "out = spark_like([1 2 3 4 5 6], {'filter:even','map:*10','reduce:sum'}, 2); "
assert val(src + "x = out.result;")[0, 0] == 120
assert list(val(src + "x = out.stageCounts;")[0]) == [3, 3, 3]
assert val(src + "x = out.shuffles;")[0, 0] == 0
# Collect without terminal action; partitions round-robin:
# data 1..6 over 2 partitions -> [1 3 5] and [2 4 6]; map:+1 each.
src2 = "out = spark_like([1 2 3 4 5 6], {'map:+1'}, 2); "
assert sorted(val(src2 + "x = out.collected;")[0]) == [2, 3, 4, 5, 6, 7]
assert list(val(src2 + "x = out.partitionSizes;")[0]) == [3, 3]
# distinct is a wide transform: one shuffle of all 6 elements.
src3 = "out = spark_like([3 1 3 2 1 3], {'distinct','sort'}, 2); "
assert list(val(src3 + "x = out.collected;")[0]) == [1, 2, 3]
assert val(src3 + "x = out.shuffles;")[0, 0] == 2
assert val(src3 + "x = out.shuffleElements;")[0, 0] == 9
# flatmap:dup then count doubles.
src4 = "out = spark_like([5 6 7], {'flatmap:dup','count'}, 3); "
assert val(src4 + "x = out.result;")[0, 0] == 6
# filter/map arithmetic chain: >2 keeps 3,4,5; ^2 -> 9,16,25; max 25.
src5 = "out = spark_like([1 2 3 4 5], {'filter:>2','map:^2','reduce:max'}, 2); "
assert val(src5 + "x = out.result;")[0, 0] == 25
# sort:desc range-partitions contiguously.
src6 = "out = spark_like([2 5 1 4], {'sort:desc'}, 2); "
assert list(val(src6 + "x = out.collected;")[0]) == [5, 4, 2, 1]
expect_error("out = spark_like([1 2], {'reduce:sum','map:+1'}, 2);")
expect_error("out = spark_like([1 2], {'frobnicate'}, 2);")
expect_error("out = spark_like([1 2], {'filter:>9','reduce:sum'}, 2);")
expect_error("out = spark_like([1 2], {'map:/0'}, 2);")
print("phase 747 spark_like: all tests passed")
