#!/usr/bin/env python3
"""Phase 748 tests: streamproc. Hand-computed expected values."""
from mr import run_source, EvalError


def val(src, var="x"):
    return run_source(src).env[var]


def expect_error(src):
    try:
        run_source(src)
    except EvalError:
        return
    raise AssertionError(f"expected EvalError: {src}")


# Tumbling size 5, lateness 2: events t=0,1,2 -> [0,5) sum 6;
# t=7 -> [5,10) sum 4, watermark 5 closes [0,5); t=3 arrives after
# that -> late, dropped; t=12 -> [10,15) sum 6.
src = "out = streamproc([0 1 2 7 3 12], [1 2 3 4 5 6], 5, 5, 2, 'sum'); "
assert list(val(src + "x = out.windowStarts;")[0]) == [0, 5, 10]
assert list(val(src + "x = out.values;")[0]) == [6, 4, 6]
assert list(val(src + "x = out.counts;")[0]) == [3, 1, 1]
assert val(src + "x = out.lateDropped;")[0, 0] == 1
assert val(src + "x = out.accepted;")[0, 0] == 5
assert val(src + "x = out.finalWatermark;")[0, 0] == 10
assert val(src + "x = out.windowKind;") == "tumbling"
# With lateness 5 the t=3 event is still on time: [0,5) sum 11.
src2 = "out = streamproc([0 1 2 7 3 12], [1 2 3 4 5 6], 5, 5, 5, 'sum'); "
assert list(val(src2 + "x = out.values;")[0]) == [11, 4, 6]
assert val(src2 + "x = out.lateDropped;")[0, 0] == 0
# Sliding size 10 slide 5, in-order events: t=1 v10 in [-5,5),[0,10);
# t=6 v20 in [0,10),[5,15); t=12 v30 in [5,15),[10,20).
src3 = "out = streamproc([1 6 12], [10 20 30], 10, 5, 0, 'sum'); "
assert list(val(src3 + "x = out.windowStarts;")[0]) == [-5, 0, 5, 10]
assert list(val(src3 + "x = out.values;")[0]) == [10, 30, 50, 30]
assert val(src3 + "x = out.windowKind;") == "sliding"
# Mean and count aggregations on one window.
src4 = "out = streamproc([0 1 2], [2 4 9], 5, 5, 0, 'mean'); "
assert val(src4 + "x = out.values;")[0, 0] == 5
src5 = "out = streamproc([0 1 2], [2 4 9], 5, 5, 0, 'count'); "
assert val(src5 + "x = out.values;")[0, 0] == 3
expect_error("out = streamproc([0 1], [1], 5);")
expect_error("out = streamproc([0 1], [1 2], 0);")
expect_error("out = streamproc([0 1], [1 2], 5, 6);")
expect_error("out = streamproc([0 1], [1 2], 5, 5, -1);")
print("phase 748 streamproc: all tests passed")
