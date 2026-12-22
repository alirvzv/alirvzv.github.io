#!/usr/bin/env python3
"""Phase 750 tests: bloomfilter. Sizing computed by hand."""
import math

from mr import run_source, EvalError


def val(src, var="x"):
    return run_source(src).env[var]


def expect_error(src):
    try:
        run_source(src)
    except EvalError:
        return
    raise AssertionError(f"expected EvalError: {src}")


# n=3, p=0.01: m = ceil(-3 ln .01 / ln^2 2) = ceil(28.75) = 29,
# k = round((29/3) ln 2) = round(6.70) = 7.
src = "bf = bloomfilter('build', {'apple','banana','cherry'}, 0.01); "
assert val(src + "x = bf.m;")[0, 0] == 29
assert val(src + "x = bf.k;")[0, 0] == 7
assert val(src + "x = bf.n;")[0, 0] == 3
assert abs(val(src + "x = bf.bitsPerItem;")[0, 0] - 29 / 3) < 1e-9
# No false negatives, ever.
hits = val(src + "x = bloomfilter('query', bf, "
                 "{'apple','banana','cherry'});")[0]
assert list(hits) == [True, True, True]
# Larger filter: false-positive rate near target. 1000 items at
# p=0.01 -> about 1% of 1000 fresh queries may hit; allow 4%.
items = ",".join(f"'item{i}'" for i in range(1000))
queries = ",".join(f"'fresh{i}'" for i in range(1000))
src2 = (f"bf = bloomfilter('build', {{{items}}}, 0.01); "
        f"x = bloomfilter('query', bf, {{{queries}}});")
fp = sum(val(src2)[0])
assert fp <= 40, fp
# Theoretical rate reported close to the 0.01 target.
theo = val(f"bf = bloomfilter('build', {{{items}}}, 0.01); "
           "x = bf.theoreticalFp;")[0, 0]
assert 0.004 < theo < 0.025, theo
# Union of two same-size filters contains both item sets; the
# sizing uses distinct count, so build both from 2 items at p=0.01.
src3 = ("a = bloomfilter('build', {'x1','x2'}, 0.01); "
        "b = bloomfilter('build', {'y1','y2'}, 0.01); "
        "u = bloomfilter('union', a, b); "
        "x = bloomfilter('query', u, {'x1','y2'});")
assert list(val(src3)[0]) == [True, True]
# Intersection keeps common items.
src4 = ("a = bloomfilter('build', {'x1','x2'}, 0.01); "
        "b = bloomfilter('build', {'x1','y2'}, 0.01); "
        "u = bloomfilter('intersect', a, b); "
        "x = bloomfilter('query', u, {'x1'});")
assert list(val(src4)[0]) == [True]
expect_error("bf = bloomfilter('build', {'a'}, 1.5);")
expect_error("bf = bloomfilter('build', {}, 0.01);")
expect_error("x = bloomfilter('query', 42, {'a'});")
expect_error("a = bloomfilter('build', {'x'}, 0.01); "
             "b = bloomfilter('build', {'x','y','z','w'}, 0.01); "
             "u = bloomfilter('union', a, b);")
print("phase 750 bloomfilter: all tests passed")
