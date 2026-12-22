#!/usr/bin/env python3
"""Phase 957 tests: matlabcompat.  Hand-counted calls and scores."""
from mr import run_source, EvalError


def run(code):
    # Build the MATLAB char vector line by line so real newlines
    # reach the builtin, as they would from a file read.
    parts = ["'" + line.replace("'", "''") + "'"
             for line in code.split("\n")]
    expr = " char(10) ".join(parts)
    if len(parts) > 1:
        expr = "[" + expr + "]"
    env = run_source(
        "[score, info] = matlabcompat(" + expr + ");").env
    return float(env["score"][0, 0]), env["info"].data[0][0]


def field(info, name):
    return float(info[name][0, 0].real)


def cells(info, name):
    return [row[0] for row in info[name].data]


def expect_error(src):
    try:
        run_source(src)
    except EvalError:
        return
    raise AssertionError(f"expected EvalError: {src}")


# zeros and mean are builtins, foo is not: 2 of 3 known.
score, info = run("x = zeros(3); y = mean(x); z = foo(x);")
assert abs(score - 200.0 / 3) < 1e-9
assert field(info, "nCalls") == 3
assert field(info, "nKnown") == 2
assert cells(info, "unknown") == ["foo"]
assert field(info, "compatible") == 0
# Fully known code scores 100 and is compatible.
score, info = run("x = zeros(3); y = mean(x);")
assert score == 100
assert field(info, "compatible") == 1
# Comments and strings never produce phantom calls.
score, info = run("% foo(x) and bar(y)\ns = 'baz(x)'; x = ones(2);")
assert score == 100
assert field(info, "nCalls") == 1
# A function defined in the script counts as known.
score, info = run(
    "function y = doubleit(x)\n y = 2 * x;\nend\nz = doubleit(3);")
assert score == 100
assert cells(info, "definedFunctions") == ["doubleit"]
# parfor is unsupported: full known ratio minus ten points.
score, info = run("parfor i = 1:3\n x = zeros(2);\nend")
assert score == 90
assert cells(info, "unsupported") == ["parfor"]
assert field(info, "compatible") == 0
# classdef plus an unknown call: 0 known of 1, minus ten, floored.
score, info = run("classdef Foo\nend\nz = nosuchfn123(1);")
assert score == 0
assert cells(info, "unsupported") == ["classdef"]
expect_error("[score, info] = matlabcompat('');")
expect_error("[score, info] = matlabcompat(3);")
print("phase 957 matlabcompat: all tests passed")
