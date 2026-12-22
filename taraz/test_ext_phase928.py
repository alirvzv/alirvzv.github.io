#!/usr/bin/env python3
"""Phase 928 tests: thompsonregex.  Classic (a|b)*abb, classes,
escapes, longest prefix, and the no-backtracking bound."""
from mr import run_source, EvalError


def run(pattern, text):
    src = (f"[matched, info] = thompsonregex('{pattern}', "
           f"'{text}');")
    env = run_source(src).env
    return float(env["matched"][0, 0]), env["info"].data[0][0]


def expect_error(pattern, text="x"):
    try:
        run_source(f"[matched, info] = thompsonregex("
                   f"'{pattern}', '{text}');")
    except EvalError:
        return
    raise AssertionError(f"expected EvalError: {pattern}")


m, info = run("(a|b)*abb", "ababb")
assert m == 1
m, info = run("(a|b)*abb", "abab")
assert m == 0
# No prefix of 'abab' ends in abb and '' is not accepted.
assert float(info["longestPrefix"][0, 0]) == -1
m, info = run("(a|b)*abb", "abbx")
assert m == 0
assert float(info["longestPrefix"][0, 0]) == 3
m, _ = run("a*b", "aaab")
assert m == 1
m, _ = run("a*b", "b")
assert m == 1
m, _ = run("a+b", "b")
assert m == 0
m, _ = run("colou?r", "color")
assert m == 1
m, _ = run("colou?r", "colour")
assert m == 1
m, _ = run("[a-c]+[0-9]", "abcba7")
assert m == 1
m, _ = run("[^a-c]+", "xyz")
assert m == 1
m, _ = run("[^a-c]+", "xya")
assert m == 0
m, _ = run(r"\d+\.\d+", "3.14")
assert m == 1
m, _ = run(r"\w+", "abc_9")
assert m == 1
m, _ = run("a.c", "axc")
assert m == 1
m, _ = run("(ab|cd)+", "abcdab")
assert m == 1
m, info = run("a*", "")
assert m == 1
assert float(info["longestPrefix"][0, 0]) == 0
# Catastrophic for backtrackers, linear here: work stays
# proportional to states x text.
m, info = run("(a*)*b", "a" * 40)
assert m == 0
states = float(info["nStates"][0, 0])
work = float(info["work"][0, 0])
assert work <= 3 * states * 41
m, _ = run("(a*)*b", "a" * 40 + "b")
assert m == 1
expect_error("(a|b")
expect_error("[a-")
expect_error("*a")
expect_error("a\\")
print("phase 928 thompsonregex: all tests passed")
