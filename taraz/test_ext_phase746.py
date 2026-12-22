#!/usr/bin/env python3
"""Phase 746 tests: mapreduce. Hand-computed expected values."""
from mr import run_source, EvalError


def val(src, var="x"):
    return run_source(src).env[var]


def expect_error(src):
    try:
        run_source(src)
    except EvalError:
        return
    raise AssertionError(f"expected EvalError: {src}")


# a:1+3+6=10 (3 records), b:2+5=7 (2), c:4 (1); keys sorted.
src = "out = mapreduce({'a','b','a','c','b','a'}, [1 2 3 4 5 6], 'sum', 2); "
assert list(val(src + "x = out.values;")[0]) == [10, 7, 4]
assert list(val(src + "x = out.counts;")[0]) == [3, 2, 1]
assert val(src + "x = out.keys{1};") == "a"
assert val(src + "x = out.mapPairs;")[0, 0] == 6
# Two mappers split [a b a]/[c b a]: combiner emits a,b + c,b,a = 5.
assert val(src + "x = out.shufflePairs;")[0, 0] == 5
assert val(src + "x = out.combinerSaved;")[0, 0] == 1
assert all(1 <= r <= 2 for r in val(src + "x = out.reducers;")[0])
# Mean must be sum/count, not mean of split means: a=(1+3+6)/3.
srcm = "out = mapreduce({'a','b','a','c','b','a'}, [1 2 3 4 5 6], 'mean', 2); "
assert abs(val(srcm + "x = out.values;")[0, 0] - 10 / 3) < 1e-12
assert val(srcm + "x = out.values;")[0, 1] == 3.5
# count/min/max/prod by hand.
base = "out = mapreduce({'x','y','x','x'}, [4 -2 7 1], '%s', 1); "
assert list(val(base % "count" + "x = out.values;")[0]) == [3, 1]
assert list(val(base % "min" + "x = out.values;")[0]) == [1, -2]
assert list(val(base % "max" + "x = out.values;")[0]) == [7, -2]
assert list(val(base % "prod" + "x = out.values;")[0]) == [28, -2]
# One reducer receives everything; result independent of reducer count.
src1 = "out = mapreduce({'a','b','a'}, [1 2 3], 'sum', 1); "
assert list(val(src1 + "x = out.reducers;")[0]) == [1, 1]
src3 = "out = mapreduce({'a','b','a'}, [1 2 3], 'sum', 3); "
assert list(val(src3 + "x = out.values;")[0]) == [4, 2]
expect_error("out = mapreduce({'a','b'}, [1], 'sum', 2);")
expect_error("out = mapreduce({'a'}, [1], 'median', 2);")
expect_error("out = mapreduce({'a'}, [1], 'sum', 0);")
print("phase 746 mapreduce: all tests passed")
