#!/usr/bin/env python3
"""Phase 917 tests: parsercomb.  Precedence, associativity,
unary minus, postfix form and errors, hand-computed."""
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


v, info = run("[value, info] = parsercomb('2*(3+4)-5');")
assert v == 9
assert info["postfix"] == "2 3 4 + * 5 -"
assert info["tree"] == "(- (* 2 (+ 3 4)) 5)"
assert float(info["nNodes"][0, 0]) == 7
# Precedence and left associativity.
v, info = run("[value, info] = parsercomb('2+3*4');")
assert v == 14 and info["postfix"] == "2 3 4 * +"
v, info = run("[value, info] = parsercomb('10-4-3');")
assert v == 3 and info["tree"] == "(- (- 10 4) 3)"
v, info = run("[value, info] = parsercomb('100/10/2');")
assert v == 5
# Unary minus binds to the factor; modulo; decimals.
v, info = run("[value, info] = parsercomb('-3+ -2');")
assert v == -5 and info["postfix"] == "3 neg 2 neg +"
v, _ = run("[value, info] = parsercomb('17%5');")
assert v == 2
v, _ = run("[value, info] = parsercomb('1.5*4');")
assert v == 6
v, _ = run("[value, info] = parsercomb('--5');")
assert v == 5
v, _ = run("[value, info] = parsercomb('-(2+3)*2');")
assert v == -10
expect_error("[value, info] = parsercomb('2+');")
expect_error("[value, info] = parsercomb('2 3');")
expect_error("[value, info] = parsercomb('(2+3');")
expect_error("[value, info] = parsercomb('1/0');")
expect_error("[value, info] = parsercomb('');")
expect_error("[value, info] = parsercomb('2+a');")
print("phase 917 parsercomb: all tests passed")
