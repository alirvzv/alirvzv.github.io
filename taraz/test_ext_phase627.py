#!/usr/bin/env python3
"""Phase 627 tests: standalone verify*, propertyTest, testReport.
Expected verdicts hand-decided."""
from mr import run_source, EvalError


def val(src, var="x"):
    return run_source(src).env[var]


def num(src):
    return float(val(src)[0, 0])


def truth(src):
    return bool(val(src)[0, 0])


def expect_error(src):
    try:
        run_source(src)
    except EvalError:
        return
    raise AssertionError(f"expected EvalError: {src}")


assert truth("[ok, msg] = verifyEqual([1 2], [1 2]); x = ok;")
assert not truth("[ok, msg] = verifyEqual([1 2], [1 3]); x = ok;")
assert val("[ok, msg] = verifyEqual([1 2], [1 3]); x = msg;") != ""
assert truth("[ok, msg] = verifyEqual(1.001, 1, 'AbsTol', 0.01); x = ok;")
assert not truth("[ok, msg] = verifyEqual(1.1, 1, 'AbsTol', 0.01); x = ok;")
assert truth("[ok, msg] = verifyEqual(101, 100, 'RelTol', 0.02); x = ok;")
assert truth("[ok, msg] = verifyEqual(NaN, NaN); x = ok;")
assert not truth("[ok, msg] = verifyEqual(true, 1); x = ok;")
assert truth("[ok, msg] = verifyEqual({1, 'a'}, {1, 'a'}); x = ok;")
assert not truth("[ok, msg] = verifyEqual(struct('x', 1), "
                 "struct('x', 2)); x = ok;")
assert truth("[ok, msg] = verifyEqual('abc', 'abc'); x = ok;")
cls = ("classdef Box; properties; x = 1; end; end; "
       "classdef Node < handle; properties; v = 0; end; end; ")
assert truth(cls + "[ok, msg] = verifyEqual(Box(), Box()); x = ok;")
assert not truth(cls + "[ok, msg] = verifyEqual(Node(), Node()); x = ok;")
assert truth(cls + "a = Node(); [ok, msg] = verifyEqual(a, a); x = ok;")

assert truth("x = assertEqual(1+1, 2);")
expect_error("assertEqual(1, 2);")

assert truth("[ok, msg] = verifyTrue(1 < 2); x = ok;")
assert not truth("[ok, msg] = verifyTrue([1 1]); x = ok;")
assert truth("[ok, msg] = verifyFalse(1 > 2); x = ok;")
assert truth("[ok, msg] = verifyEmpty([]); x = ok;")
assert not truth("[ok, msg] = verifyEmpty(0); x = ok;")
assert truth("[ok, msg] = verifyNotEmpty('a'); x = ok;")
assert truth("[ok, msg] = verifySize(zeros(2, 3), [2 3]); x = ok;")
assert not truth("[ok, msg] = verifySize(zeros(2, 3), [3 2]); x = ok;")
assert truth("[ok, msg] = verifyLength([1 2 3], 3); x = ok;")
assert truth("[ok, msg] = verifyClass(3, 'double'); x = ok;")
assert not truth("[ok, msg] = verifyClass(3, 'logical'); x = ok;")
assert truth("[ok, msg] = verifySubstring('hello', 'ell'); x = ok;")
assert not truth("[ok, msg] = verifySubstring('hello', 'z'); x = ok;")
assert truth("[ok, msg] = verifyGreaterThan([3 4], 2); x = ok;")
assert not truth("[ok, msg] = verifyGreaterThan([3 1], 2); x = ok;")
assert truth("[ok, msg] = verifyGreaterThanOrEqualTo(2, 2); x = ok;")
assert truth("[ok, msg] = verifyLessThan(2, 3); x = ok;")
assert truth("[ok, msg] = verifyLessThanOrEqualTo(2, 2); x = ok;")

assert truth("[ok, msg] = verifyError(@() error('taraz:x', 'bad'), "
             "'taraz:x'); x = ok;")
assert not truth("[ok, msg] = verifyError(@() error('taraz:x', 'bad'), "
                 "'taraz:y'); x = ok;")
assert not truth("[ok, msg] = verifyError(@() 1, 'taraz:x'); x = ok;")
assert truth("[ok, msg] = verifyError(@() error('bad')); x = ok;")

# propertyTest hand count: x = i-50 for i=1..100, x*x>=0 always true
assert num("r = propertyTest(@(x) x*x >= 0, @(i) i-50, 100); "
           "x = r.Passed;") == 100
# x > 0 fails for i-50 <= 0, i.e. i = 1..50 -> 50 failures
assert num("r = propertyTest(@(x) x > 0, @(i) i-50, 100); "
           "x = r.Failed;") == 50
assert num("r = propertyTest(@(x) x > 0, @(i) i-50, 100); "
           "x = r.PassRate;") == 0.5
assert num("r = propertyTest(@(x) x > 0, @(i) i-50, 100); "
           "x = r.Failures(1).Index;") == 1
assert num("r = propertyTest(@(x) x > 0, @(i) i-50, 100); "
           "f = r.Failures(50); x = f.Input{1};") == 0
# seeded random property: rand in [0,1) always
assert num("r = propertyTest(@(x) x >= 0 && x < 1, @(i) rand(), 50, "
           "'Seed', 7); x = r.Passed;") == 50

# testReport over a real runtests run: one pass, one fail
src = ("classdef T < matlab.unittest.TestCase; methods (Test); "
       "function a(tc); tc.verifyTrue(true); end; "
       "function b(tc); tc.verifyTrue(false); end; end; end; "
       "[s, text] = testReport(runtests('T')); ")
assert num(src + "x = s.Total;") == 2
assert num(src + "x = s.Passed;") == 1
assert num(src + "x = s.Failed;") == 1
assert num(src + "x = s.PassRate;") == 0.5
assert val(src + "x = s.FailedNames{1};") == "T/b"
assert "شکست: T/b" in val(src + "x = text;")
expect_error("[s, text] = testReport(3);")
print("phase 627 unittest2: all tests passed")
