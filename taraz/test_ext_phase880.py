#!/usr/bin/env python3
"""Phase 880 tests: inlineopt.  x*x+1 with x:=a+b inlines to
(a+b)*(a+b)+1; a huge argument used 8 times exceeds a small
budget and is refused with the body unchanged."""
from mr import run_source, EvalError


def run(src):
    env = run_source(src).env
    return env["s"], env["info"].data[0][0]


def field(info, name):
    return float(info[name][0, 0].real)


def expect_error(src):
    try:
        run_source(src)
    except EvalError:
        return
    raise AssertionError(f"expected EvalError: {src}")


s, info = run("[s, info] = inlineopt('x*x+1', 'x', 'a+b');")
assert s == "(a+b)*(a+b)+1"
assert field(info, "inlined") == 1
assert field(info, "substitutions") == 2
assert field(info, "argNodes") == 3
# Single use, no parentheses needed.
s, info = run("[s, info] = inlineopt('x+1', 'x', 'a');")
assert s == "a+1"
assert field(info, "substitutions") == 1
# Variable absent: nothing to inline.
s, info = run("[s, info] = inlineopt('y+1', 'x', 'a+b');")
assert s == "y+1"
assert field(info, "inlined") == 0
assert field(info, "substitutions") == 0
# Cost refusal: 8 uses of a 15-node argument, budget 20.
s, info = run("[s, info] = inlineopt('x+x+x+x+x+x+x+x', 'x', "
              "'a+b+c+d+e+f+g+h', 20);")
assert field(info, "inlined") == 0
assert s == "x+x+x+x+x+x+x+x"
assert field(info, "resultNodes") > 20
assert info["reason"]
# Same call under the default budget inlines.
s, info = run("[s, info] = inlineopt('x+x', 'x', 'a+b');")
assert s == "a+b+(a+b)"
assert field(info, "inlined") == 1
expect_error("[s, info] = inlineopt('x+', 'x', 'a');")
expect_error("[s, info] = inlineopt('x', '1x', 'a');")
print("phase 880 inlineopt: all tests passed")
