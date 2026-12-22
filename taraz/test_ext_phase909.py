#!/usr/bin/env python3
"""Phase 909 tests: ropestring.  Hand-indexed example; every
substring of a fixed text against plain slicing as oracle."""
from mr import run_source, EvalError


def run(src):
    env = run_source(src).env
    return env["sub"], env["info"].data[0][0]


def field(info, name):
    return float(info[name][0, 0].real)


def expect_error(src):
    try:
        run_source(src)
    except EvalError:
        return
    raise AssertionError(f"expected EvalError: {src}")

# 'hello brave new world' (21 chars); positions 7..11 = 'brave'.
sub, info = run(
    "[sub, info] = ropestring("
    "{'hello ', 'brave ', 'new ', 'world'}, 7, 11);")
assert sub == "brave"
assert info["full"] == "hello brave new world"
assert info["left"] == "hello brave"
assert info["right"] == " new world"
assert field(info, "length") == 21
assert field(info, "leaves") == 4
assert field(info, "height") == 2
# Whole text and single characters at both ends.
sub, info = run("[sub, info] = ropestring({'ab', 'cd'}, 1, 4);")
assert sub == "abcd"
assert info["left"] == "abcd"
assert info["right"] == ""
sub, info = run("[sub, info] = ropestring({'ab', 'cd'}, 4, 4);")
assert sub == "d"
assert info["left"] == "abcd"
sub, info = run("[sub, info] = ropestring({'ab', 'cd'}, 2, 3);")
assert sub == "bc"
assert info["left"] == "abc"
assert info["right"] == "d"
# Single leaf: height 0.
sub, info = run("[sub, info] = ropestring({'solo'}, 2, 3);")
assert sub == "ol"
assert field(info, "height") == 0
# Oracle: all substrings of a fixed multi-piece text.
parts = ["the ", "quick ", "brown ", "fox ", "jumps"]
text = "".join(parts)
cell = "{" + ", ".join("'%s'" % p for p in parts) + "}"
for lo in range(1, len(text) + 1):
    for hi in range(lo, len(text) + 1):
        sub, info = run(
            "[sub, info] = ropestring(%s, %d, %d);"
            % (cell, lo, hi))
        assert sub == text[lo - 1:hi], (lo, hi)
        assert info["left"] == text[:hi], (lo, hi)
        assert info["right"] == text[hi:], (lo, hi)
expect_error("[sub, info] = ropestring({'ab'}, 1, 3);")
expect_error("[sub, info] = ropestring({'ab'}, 2, 1);")
expect_error("[sub, info] = ropestring({'', ''}, 1, 1);")
expect_error("[sub, info] = ropestring([1 2], 1, 1);")
print("phase 909 ropestring: all tests passed")
