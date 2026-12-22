#!/usr/bin/env python3
"""Phase 918 tests: prattparse.  Binding powers hand-checked:
-2^2=-4, 2^3^2=512, factorial, ternary, comparisons."""
from mr import run_source, EvalError


def run(src):
    env = run_source(src).env
    return float(env["value"][0, 0]), env["info"].data[0][0]


def expect_error(src):
    try:
        run_source(src)
    except EvalError:
        return
    raise AssertionError(f"expected EvalError: {src}")


v, info = run("[value, info] = prattparse('2+3*4^2');")
assert v == 50
assert info["tree"] == "(+ 2 (* 3 (^ 4 2)))"
assert info["postfix"] == "2 3 4 2 ^ * +"
v, info = run("[value, info] = prattparse('-2^2');")
assert v == -4 and info["tree"] == "(neg (^ 2 2))"
v, info = run("[value, info] = prattparse('2^3^2');")
assert v == 512 and info["tree"] == "(^ 2 (^ 3 2))"
v, _ = run("[value, info] = prattparse('3!+1');")
assert v == 7
v, _ = run("[value, info] = prattparse('(3+1)!');")
assert v == 24
v, info = run("[value, info] = prattparse('1<2?10:20');")
assert v == 10 and info["tree"] == "(?: (< 1 2) 10 20)"
v, _ = run("[value, info] = prattparse('2>3?10:20');")
assert v == 20
# Ternary is right-associative and lazy in evaluation.
v, _ = run("[value, info] = prattparse('0?1:0?2:3');")
assert v == 3
v, _ = run("[value, info] = prattparse('1?5:1/0');")
assert v == 5
v, _ = run("[value, info] = prattparse('3==3');")
assert v == 1
v, _ = run("[value, info] = prattparse('3!=3');")
assert v == 0
v, _ = run("[value, info] = prattparse('10-4-3');")
assert v == 3
v, _ = run("[value, info] = prattparse('2*-3');")
assert v == -6
expect_error("[value, info] = prattparse('2+');")
expect_error("[value, info] = prattparse('2 3');")
expect_error("[value, info] = prattparse('1?2');")
expect_error("[value, info] = prattparse('(-1)!');")
expect_error("[value, info] = prattparse('1/0');")
expect_error("[value, info] = prattparse('2@3');")
print("phase 918 prattparse: all tests passed")
