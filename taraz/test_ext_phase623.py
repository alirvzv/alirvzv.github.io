#!/usr/bin/env python3
"""Phase 623 tests: anonymous-function utilities.  Values are
hand-computed (e.g. compose (x+1) after (2x) at 10 is 21)."""
from mr import run_source, EvalError


def val(src, var="x"):
    return run_source(src).env[var]


def num(src):
    return float(val(src)[0, 0])


def expect_error(src):
    try:
        run_source(src)
    except EvalError:
        return
    raise AssertionError(f"expected EvalError: {src}")


assert num("x = feval(@(x) x^2, 9);") == 81
assert num("x = feval('sqrt', 16);") == 4
assert num("function [a, b] = dm(x); a = x+1; b = x-1; end; "
           "[p, q] = feval(@dm, 10); x = q;") == 9
expect_error("x = feval(3, 1);")

assert val("x = func2str(@(x) x+1);") == "@(x) x+1"
assert val("x = func2str(@(x) x*2+1);") == "@(x) x*2+1"
assert val("x = func2str(@(x) (x+1)*2);") == "@(x) (x+1)*2"
assert val("x = func2str(@(a, b) a-b);") == "@(a,b) a-b"
assert val("x = func2str(@sqrt);") == "sqrt"
assert val("x = func2str(@(x) sin(x)+x.^2);") == "@(x) sin(x)+x.^2"

assert num("f = str2func('@(x) x+1'); x = f(41);") == 42
assert num("f = str2func('sqrt'); x = f(25);") == 5
assert num("f = str2func('@(x, y) x*y'); x = f(6, 7);") == 42
expect_error("f = str2func('@(x) x; disp(1)');")
expect_error("f = str2func('not a name');")
# round trip: func2str then str2func computes the same
assert num("f = @(x) x*3-1; g = str2func(func2str(f)); x = g(10);") == 29

assert val("s = functions(@(x) x+1); x = s.type;") == "anonymous"
assert val("s = functions(@sqrt); x = s.type;") == "simple"
assert num("s = functions(@(x, y) x+y); x = s.numInputs;") == 2
assert val("a = 3; f = @(x) x+a; s = functions(f); "
           "x = s.capturedNames{1};") == "a"
assert num("a = 3; f = @(x) x+a; s = functions(f); "
           "w = s.workspace{1}; x = w.a;") == 3
# captured by value: later change does not leak into the handle
assert num("a = 3; f = @(x) x+a; a = 100; x = f(1);") == 4

assert num("h = composeFunction(@(x) x+1, @(x) x*2); x = h(10);") == 21
assert num("h = composeFunction(@(x) x^2, @(x) x+1, @(x) x*2); "
           "x = h(3);") == 49  # ((3*2)+1)^2
assert num("h = composeFunction('sqrt', @(x) x^2); x = h(9);") == 9
expect_error("h = composeFunction(@(x) x);")

assert num("h = partialApply(@(a, b) a*10+b, 4); x = h(2);") == 42
assert num("h = partialApply(@(a, b, c) a+b+c, 1, 2); x = h(3);") == 6
assert num("h = partialApply(@(a) a*2); x = h(21);") == 42
assert num("h = flipFunction(@(a, b) a-b); x = h(3, 10);") == 7
assert num("h = flipFunction(@(a, b, c) a*100+b*10+c); "
           "x = h(1, 2, 3);") == 213

# memoize: the underlying function runs once per distinct input.
# A persistent counter inside a user function proves the call count.
src = ("function y = counted(x); persistent n; "
       "if isempty(n); n = 0; end; n = n+1; y = x*10 + n; end; "
       "mf = memoize(@counted); "
       "a = mf(1); b = mf(1); c = mf(2); ")
# a = 10+1, b from cache = 11, c = 20+2 (second real call)
assert num(src + "x = a;") == 11
assert num(src + "x = b;") == 11
assert num(src + "x = c;") == 22
assert num(src + "i = memoizeInfo(mf); x = i.Hits;") == 1
assert num(src + "i = memoizeInfo(mf); x = i.Misses;") == 2
assert num(src + "i = memoizeInfo(mf); x = i.CacheSize;") == 2
# clearing forces recomputation (counter advances to 3)
assert num(src + "clearAllMemoizedCaches(); x = mf(1);") == 13
expect_error("i = memoizeInfo(@(x) x);")
# matrix and text arguments key by value
assert num("mf = memoize(@(A) sum(A(:))); "
           "x = mf([1 2; 3 4]) + mf([1 2; 3 4]);") == 20
print("phase 623 anonymous2: all tests passed")
