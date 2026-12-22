#!/usr/bin/env python3
"""Phase 756 tests: vectorclock. Clocks computed by hand."""
from mr import run_source, EvalError


def val(src, var="x"):
    return run_source(src).env[var]


def expect_error(src):
    try:
        run_source(src)
    except EvalError:
        return
    raise AssertionError(f"expected EvalError: {src}")


# Events: 1:local -> [1 0]; 2:local -> [0 1]; 1:send:2 -> [2 0];
# 2:recv:1 merges [2 0] with [0 1] then ticks -> [2 2];
# 2:local -> [2 3].
src = ("out = vectorclock(2, {'1:local','2:local','1:send:2',"
       "'2:recv:1','2:local'}); ")
clocks = val(src + "x = out.clocks;")
assert [list(r) for r in clocks] == [[1, 0], [0, 1], [2, 0],
                                     [2, 2], [2, 3]]
hb = val(src + "x = out.happensBefore;")
# Event 1 happens before 3,4,5; event 2 before 4,5; 1 and 2 concurrent.
assert hb[0, 2] and hb[0, 3] and hb[0, 4]
assert hb[1, 3] and hb[1, 4]
assert not hb[0, 1] and not hb[1, 0]
assert not hb[1, 2] and not hb[2, 1]  # 2:local vs 1:send concurrent
# Concurrent pairs: (1,2) and (2,3) only.
assert val(src + "x = out.concurrentCount;")[0, 0] == 2
pairs = val(src + "x = out.concurrentPairs;")
assert [list(r) for r in pairs] == [[1, 2], [2, 3]]
final = val(src + "x = out.finalClocks;")
assert [list(r) for r in final] == [[2, 0], [2, 3]]
assert val(src + "x = out.undelivered;")[0, 0] == 0
# Three processes, chain 1->2->3: transitive happens-before.
src2 = ("out = vectorclock(3, {'1:send:2','2:recv:1','2:send:3',"
        "'3:recv:2'}); ")
clocks2 = val(src2 + "x = out.clocks;")
assert [list(r) for r in clocks2] == [[1, 0, 0], [1, 1, 0],
                                      [1, 2, 0], [1, 2, 1]]
hb2 = val(src2 + "x = out.happensBefore;")
assert hb2[0, 3] and val(src2 + "x = out.concurrentCount;")[0, 0] == 0
expect_error("out = vectorclock(2, {'2:recv:1'});")
expect_error("out = vectorclock(2, {'3:local'});")
expect_error("out = vectorclock(2, {'1:send:1'});")
expect_error("out = vectorclock(2, {'hello'});")
print("phase 756 vectorclock: all tests passed")
