#!/usr/bin/env python3
"""Phase 625 tests: persistent/global management.  Counter values
hand-tracked."""
from mr import run_source, EvalError

CNT = ("function y = cnt(); persistent n; "
       "if isempty(n); n = 0; end; n = n+1; y = n; end; ")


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


# globals: snapshot, programmatic get/set, presence, clearing
assert num("global g; g = 7; s = globalVars(); x = s.g;") == 7
assert num("setGlobal('g', 7); global g; x = g;") == 7
assert num("global g; g = 7; x = getGlobal('g');") == 7
assert num("x = getGlobal('nope', 42);") == 42
expect_error("x = getGlobal('nope');")
assert bool(val("global g; g = 7; x = isGlobal('g');")[0, 0]) is True
assert bool(val("x = isGlobal('g');")[0, 0]) is False
assert num("global g; g = 7; n = clearGlobals('g'); x = n;") == 1
assert bool(val("global g; g = 7; clearGlobals('g'); "
                "x = isGlobal('g');")[0, 0]) is False
assert num("global a b; a = 1; b = 2; x = clearGlobals();") == 2
expect_error("setGlobal('not a name', 1);")

# persistent snapshot and table
assert num(CNT + "cnt(); cnt(); s = persistentVars('cnt'); x = s.n;") == 2
assert val(CNT + "cnt(); t = persistentVars(); x = t.Function;") == "cnt"
assert num(CNT + "cnt(); t = persistentVars(); x = t.Count;") == 1
expect_error(CNT + "s = persistentVars('cnt');")  # never called
assert num(CNT + "cnt(); i = persistentInfo(); "
                 "x = i.PersistentVariableCount;") == 1
assert val(CNT + "cnt(); i = persistentInfo(); "
                 "x = i.PersistentFunctions{1};") == "cnt"

# pre-seeding persistent state before the first call
assert num(CNT + "setPersistent('cnt', 'n', 41); x = cnt();") == 42
assert num(CNT + "cnt(); cnt(); x = getPersistent('cnt', 'n');") == 2
assert num("x = getPersistent('cnt', 'n', -1);") == -1
expect_error("x = getPersistent('cnt', 'n');")

# clearing one function resets only it
two = (CNT + "function y = cnt2(); persistent m; "
       "if isempty(m); m = 0; end; m = m+10; y = m; end; "
       "cnt(); cnt(); cnt2(); ")
assert num(two + "clearPersistent('cnt'); x = cnt();") == 1
assert num(two + "clearPersistent('cnt'); x = cnt2();") == 20
assert num(two + "x = clearPersistent('cnt');") == 1
assert num(CNT + "x = clearPersistent('cnt');") == 0
assert num(two + "clearPersistent(); x = cnt2();") == 10
print("phase 625 persistent2: all tests passed")
