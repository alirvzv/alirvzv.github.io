#!/usr/bin/env python3
"""Phase 624 tests: closures.  Counter arithmetic hand-computed."""
from mr import run_source, EvalError

MAKE = ("function [inc, get] = makePair(); c = 0; "
        "function y = incFn(); c = c+1; y = c; end; "
        "function y = getFn(); y = c; end; "
        "inc = @incFn; get = @getFn; end; ")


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


# nested closure: siblings share the enclosing workspace live
assert num(MAKE + "[inc, get] = makePair(); inc(); inc(); x = get();") == 2
assert val(MAKE + "[inc, get] = makePair(); i = closureInfo(inc); "
                  "x = i.Type;") == "nested"
assert val(MAKE + "[inc, get] = makePair(); i = closureInfo(inc); "
                  "x = i.FunctionName;") == "incFn"
assert val(MAKE + "[inc, get] = makePair(); i = closureInfo(inc); "
                  "x = i.SharedNames{1};") == "c"
assert num(MAKE + "[inc, get] = makePair(); inc(); inc(); inc(); "
                  "s = sharedVariables(inc); x = s.c;") == 3
# writing through the shared variable is seen by both siblings
assert num(MAKE + "[inc, get] = makePair(); "
                  "setSharedVariable(inc, 'c', 41); x = inc();") == 42
assert num(MAKE + "[inc, get] = makePair(); "
                  "setSharedVariable(get, 'c', 7); x = get();") == 7
expect_error(MAKE + "[inc, get] = makePair(); "
                    "setSharedVariable(inc, 'nope', 1);")
expect_error("a = 3; f = @(x) x+a; setSharedVariable(f, 'a', 9);")

assert bool(val(MAKE + "[inc, get] = makePair(); x = isClosure(inc);")[0, 0])
assert bool(val("a = 3; f = @(x) x+a; x = isClosure(f);")[0, 0]) is True
assert bool(val("f = @(x) x+1; x = isClosure(f);")[0, 0]) is False
assert bool(val("x = isClosure(@sqrt);")[0, 0]) is False
assert val("a = 3; f = @(x) x+a; s = sharedVariables(f); x = s.a;") \
    .tolist() == [[3.0]]
assert val("i = closureInfo(@sqrt); x = i.Type;") == "named"

# makeCounter: initial 10, step 5 -> 15, 20; get 20; reset 10
src = "[inc, get, reset] = makeCounter(10, 5); "
assert num(src + "x = inc();") == 15
assert num(src + "inc(); x = inc();") == 20
assert num(src + "inc(); inc(); x = get();") == 20
assert num(src + "inc(); reset(); x = get();") == 10
assert num(src + "x = inc(100);") == 110
assert num("[inc, get, reset] = makeCounter(); x = inc() + inc();") == 3
# independent counters do not interfere
assert num("[a, ga, ra] = makeCounter(); [b, gb, rb] = makeCounter(100); "
           "a(); a(); b(); x = ga() * 1000 + gb();") == 2101
expect_error("[inc, get, reset] = makeCounter(1, 2, 3);")
print("phase 624 nestedfun: all tests passed")
