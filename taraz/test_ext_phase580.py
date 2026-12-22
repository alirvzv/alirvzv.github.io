#!/usr/bin/env python3
"""Phase 580 tests: categorical2. Hand-counted categories."""
import math

import numpy as np

from mr import run_source, EvalError


def val(src, var):
    return run_source(src).env[var]


def expect_error(src):
    try:
        run_source(src)
    except EvalError:
        return
    raise AssertionError(f"expected EvalError: {src}")


# a x3, b x2, c x1. TopK 2 -> c becomes Other; order by count a,b,Other.
src = ("C = categorical({'a';'b';'a';'c';'a';'b'}); "
       "[C2, info] = categorical2(C, 'TopK', 2, 'OrderBy', 'count'); ")
cats = val(src + "x = categories(C2);", "x")
assert [r[0] for r in cats.data] == ["a", "b", "Other"]
assert list(val(src + "x = info.counts;", "x").ravel()) == [3, 2, 1]
assert np.allclose(val(src + "x = info.proportions;", "x").ravel(),
                   [0.5, 1 / 3, 1 / 6])
# entropy of (1/2,1/3,1/6)
want = -(0.5 * math.log2(0.5) + (1 / 3) * math.log2(1 / 3)
         + (1 / 6) * math.log2(1 / 6))
assert abs(float(val(src + "x = info.entropyBits;", "x")[0, 0])
           - want) < 1e-12
assert val(src + "x = info.mode;", "x") == "a"
# codes: a=1,b=2,Other=3 in original positions
assert list(val(src + "x = double(C2);", "x").ravel()) == [1, 2, 1, 3, 1, 2]

# Merge low+mid -> 'notHigh'; ordinal preserved/set.
src = ("C = categorical({'low';'mid';'high';'low'}); "
       "[C2, info] = categorical2(C, 'Merge', {'low','mid','notHigh'}, "
       "'Ordinal', true); ")
cats = val(src + "x = categories(C2);", "x")
assert [r[0] for r in cats.data] == ["high", "notHigh"]
assert list(val(src + "x = info.counts;", "x").ravel()) == [1, 3]
assert bool(val(src + "x = isordinal(C2);", "x")[0, 0]) is True

# MinCount 2 collapses singletons into named Other.
src = ("C = categorical({'a';'a';'b';'c'}); "
       "[C2, info] = categorical2(C, 'MinCount', 2, 'Other', 'rare'); ")
assert list(val(src + "x = info.counts;", "x").ravel()) == [2, 2]
cats = val(src + "x = categories(C2);", "x")
assert [r[0] for r in cats.data] == ["a", "rare"]

# Rename + alpha order.
src = ("C = categorical({'b';'a';'b'}); "
       "C2 = categorical2(C, 'Rename', {'b','beta'}, 'OrderBy', "
       "'alpha'); ")
cats = val(src + "x = categories(C2);", "x")
assert [r[0] for r in cats.data] == ["a", "beta"]

# Unused category dropped by default, kept with DropUnused false.
src = ("C = categorical({'a';'a'}, {'a','b','c'}); "
       "[C2, info] = categorical2(C); ")
assert float(val(src + "x = info.categoryCount;", "x")[0, 0]) == 1
src = ("C = categorical({'a';'a'}, {'a','b','c'}); "
       "[C2, info] = categorical2(C, 'DropUnused', false); ")
assert float(val(src + "x = info.categoryCount;", "x")[0, 0]) == 3

expect_error("C2 = categorical2({'a';'b'});")
expect_error("C = categorical({'a';'b'}); C2 = categorical2(C, 'Merge', {'a','zz','x'});")
expect_error("C = categorical({'a';'b'}); C2 = categorical2(C, 'TopK', 0);")
print("phase 580 categorical2: all tests passed")
