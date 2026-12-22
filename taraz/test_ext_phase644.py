#!/usr/bin/env python3
"""Phase 644 tests: regex2 modes, flags, guards."""
from mr import run_source, EvalError


def val(src, var):
    return run_source(src).env[var]


def expect_error(src):
    try:
        run_source(src)
    except EvalError:
        return
    raise AssertionError(f"expected EvalError: {src}")

# match mode with 1-based positions.
src = "[m, s, e] = regex2('[0-9]+', 'a12 b345'); "
assert val(src, "m").flat_column_major() == ["12", "345"]
assert val(src, "s")[0].tolist() == [2.0, 6.0]
assert val(src, "e")[0].tolist() == [3.0, 8.0]
# Case-insensitive flag.
assert val("[m, s] = regex2('cat', 'Cat CAT cat', 'match', 'i');",
           "m").flat_column_major() == ["Cat", "CAT", "cat"]
# Named groups (MATLAB syntax) become a struct array; lookahead.
src2 = "[t, n] = regex2('(?<w>[a-z]+)(?=ing)', 'running jumping', " \
       "'tokens'); "
rows = val(src2, "t").data
assert [r[0]["w"] for r in rows] == ["runn", "jump"]
assert float(val(src2, "n")[0, 0]) == 2
# Unnamed capture groups become a cell matrix.
src3 = "[t, n] = regex2('([0-9]+)-([0-9]+)', 'a 12-34 b 56-78', " \
       "'tokens'); "
assert val(src3, "t").data == [["12", "34"], ["56", "78"]]
# Lookbehind and non-greedy quantifier.
assert val("[m, s] = regex2('(?<=price: )[0-9]+', 'price: 42');",
           "m").flat_column_major() == ["42"]
assert val("[m, s] = regex2('<.+?>', '<a><b>');",
           "m").flat_column_major() == ["<a>", "<b>"]
# split / replace with $1 / test.
assert val("[p, n] = regex2(', *', 'a, b,c', 'split');",
           "p").flat_column_major() == ["a", "b", "c"]
src4 = "[o, c] = regex2('([0-9]+)-([0-9]+)', 'a 12-34 b', " \
       "'replace', '$2/$1'); "
assert val(src4, "o") == "a 34/12 b"
assert float(val(src4, "c")[0, 0]) == 1
assert bool(val("x = regex2('^h.llo$', 'hello', 'test');",
                "x")[0, 0]) is True
assert bool(val("x = regex2('^h.llo$', 'hallo world', 'test');",
                "x")[0, 0]) is False
# Multiline flag anchors per line.
assert val("[m, s] = regex2('^[a-z]+', ['one' char(10) 'two'], "
           "'match', 'm');",
           "m").flat_column_major() == ["one", "two"]
# No match: empty cell, empty positions.
src5 = "[m, s, e] = regex2('zzz', 'abc'); "
assert val(src5, "m").flat_column_major() == []
# Guards: catastrophic pattern, invalid pattern, bad mode.
expect_error("[m, s] = regex2('(a+)+$', 'aaaaaaaaaa');")
expect_error("[m, s] = regex2('([', 'abc');")
expect_error("[m, s] = regex2('a', 'abc', 'bogus');")
expect_error("[o, c] = regex2('a', 'abc', 'replace');")
print("phase 644 regex2: all tests passed")
