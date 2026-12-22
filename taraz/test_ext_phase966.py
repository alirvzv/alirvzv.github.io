#!/usr/bin/env python3
"""Phase 966 tests: doclint.  A hand-built three-part help scores
100; a one-liner collects every structural deduction."""
from mr import run_source, EvalError


def run(src):
    env = run_source(src).env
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


# Perfect draft: signature, description, worked example.
score, info = run(
    "t = ['y = myfn(x)' char(10) "
    "'توضیح کافی و روشن برای این تابع تازه' char(10) "
    "'مثال: y = myfn(2)']; [score, info] = doclint(t);")
assert score == 100
assert field(info, "nIssues") == 0
assert field(info, "hasSignature") == 1
assert field(info, "hasDescription") == 1
assert field(info, "hasExample") == 1
# One-liner: too-few-lines 30 + signature 20 + example 30 +
# description 20 = 100 deducted, floored at zero.
score, info = run("[score, info] = doclint('hello');")
assert score == 0
assert set(cells(info, "issues")) == {
    "too-few-lines", "signature", "example", "description"}
# Missing only the example: 100 - 30 = 70.
score, info = run(
    "t = ['y = myfn(x)' char(10) "
    "'توضیح کافی و روشن برای این تابع تازه' char(10) "
    "'بدون مثال']; [score, info] = doclint(t);")
assert score == 70
assert cells(info, "issues") == ["example"]
# A registered builtin lints its own help by name.
score, info = run("[score, info] = doclint('zeros');")
assert info["target"] == "zeros"
assert field(info, "hasExample") == 1
assert field(info, "hasSignature") == 1
assert score == 100
expect_error("[score, info] = doclint('');")
expect_error("[score, info] = doclint(3);")
print("phase 966 doclint: all tests passed")
