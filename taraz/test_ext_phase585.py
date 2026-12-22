#!/usr/bin/env python3
"""Phase 585 tests: structfun2. Hand-computed transforms."""
import numpy as np

from mr import run_source, EvalError


def val(src, var):
    return run_source(src).env[var]


def num(src, var="x"):
    return float(val(src, var)[0, 0])


def expect_error(src):
    try:
        run_source(src)
    except EvalError:
        return
    raise AssertionError(f"expected EvalError: {src}")


# Recursive square: a=3->9, b.c=4->16; visited 2 leaves.
src = ("S = struct('a', 3, 'b', struct('c', 4)); "
       "[T, info] = structfun2(@(v) v^2, S); x = T.a; y = T.b.c; ")
assert num(src) == 9 and num(src, "y") == 16
assert num(src + "x = info.visited;") == 2
paths = val(src + "x = info.paths;", "x")
assert [r[0] for r in paths.data] == ["S.a", "S.b.c"]

# Non-recursive: f sees the nested struct itself (here: count fields
# via a function returning 1 for struct? use @(v) 1 constant).
src = ("S = struct('a', 3, 'b', struct('c', 4)); "
       "T = structfun2(@(v) 1, S, 'Recursive', false); x = T.a; y = T.b; ")
assert num(src) == 1 and num(src, "y") == 1

# Fields restriction: only 'a' transformed.
src = ("S = struct('a', 3, 'b', 4); "
       "T = structfun2(@(v) v*10, S, 'Fields', {'a'}); x = T.a; y = T.b; ")
assert num(src) == 30 and num(src, "y") == 4

# Struct array: S(1).a=1, S(2).a=2 -> squared 1,4.
src = ("S = struct('a', {1, 2}); [T, info] = structfun2(@(v) v^2, S); "
       "x = T(2).a; ")
assert num(src) == 4
assert num(src + "x = info.visited;") == 2

# PassPath: function receives path as second argument; return its
# length. 'S.a' length 3, 'S.bb' length 4.
src = ("S = struct('a', 0, 'bb', 0); "
       "T = structfun2(@(v, p) strlength(string(p)), S, 'PassPath', "
       "true); x = T.a; y = T.bb; ")
assert num(src) == 3 and num(src, "y") == 4

# ErrorHandler skip: sqrt of negative in this engine? use a function
# that errors on text: v+1 on 'text' errors; numeric leaf still maps.
src = ("S = struct('a', [1 2; 3 4], 'b', 7); "
       "[T, info] = structfun2(@(v) v(1, 2), S, 'ErrorHandler', "
       "'skip'); x = T.a; y = T.b; ")
assert num(src) == 2 and num(src, "y") == 7
assert num(src + "x = info.skipped;") == 1
# Default stop propagates the error.
expect_error("S = struct('a', [1 2; 3 4], 'b', 7); "
             "T = structfun2(@(v) v(1, 2), S);")

# Named builtin as function: sqrt fields.
src = "S = struct('a', 9, 'b', 16); T = structfun2('sqrt', S); x = T.b; "
assert num(src) == 4

expect_error("T = structfun2(@(v) v, [1 2]);")
expect_error("T = structfun2(3, struct('a', 1));")
print("phase 585 structfun2: all tests passed")
