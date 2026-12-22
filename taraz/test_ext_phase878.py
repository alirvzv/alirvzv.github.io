#!/usr/bin/env python3
"""Phase 878 tests: constfold.  Exact folded strings, computed
by hand: 2*3+x+4*5 -> x+26; sin(0)+y*2*3 -> 6*y."""
from mr import run_source, EvalError


def run(expr):
    env = run_source(f"[s, info] = constfold('{expr}');").env
    return env["s"], env["info"].data[0][0]


def field(info, name):
    return float(info[name][0, 0].real)


def expect_error(src):
    try:
        run_source(src)
    except EvalError:
        return
    raise AssertionError(f"expected EvalError: {src}")


s, info = run("2*3+x+4*5")
assert s == "x+26"
assert field(info, "folds") >= 2
assert field(info, "nodesAfter") < field(info, "nodesBefore")
assert field(info, "reductionPercent") > 0
s, info = run("x*1+0")
assert s == "x"
s, info = run("sin(0)+y*2*3")
assert s == "6*y"
s, info = run("x*0")
assert s == "0"
s, info = run("x^1+y^0")
assert s == "x+1"
s, info = run("x/1")
assert s == "x"
# Nothing to fold: unchanged, zero folds.
s, info = run("x+y")
assert s == "x+y"
assert field(info, "folds") == 0
# Pure constant.
s, info = run("2+3*4")
assert s == "14"
# Parentheses preserved where precedence needs them.
s, info = run("(x+1)*2")
assert s == "2*(x+1)"
expect_error("[s, info] = constfold('x+');")
expect_error("[s, info] = constfold('system(x)');")
print("phase 878 constfold: all tests passed")
