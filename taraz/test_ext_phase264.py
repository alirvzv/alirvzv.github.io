#!/usr/bin/env python3
"""Phase 264 tests: urlcodec. Hand-computed expected values."""
import math

from mr import run_source, EvalError


def val(src, var):
    return run_source(src).env[var]


def num(src, var="x"):
    return float(val(src, var)[0, 0])


def expect_error(src):
    try:
        run_source(src)
    except EvalError:
        return
    raise AssertionError(f"expected EvalError: {src}")

assert val("x = urlencode('a b&c=d');", "x") == "a%20b%26c%3Dd"
assert val("x = urlencode('Az09-_.~');", "x") == "Az09-_.~"
assert val("x = urlencode('100%');", "x") == "100%25"
# سلام in UTF-8: D8 B3 D9 84 D8 A7 D9 85
assert val("x = urlencode('سلام');", "x") == "%D8%B3%D9%84%D8%A7%D9%85"
assert val("x = urldecode('a%20b%26c%3Dd');", "x") == "a b&c=d"
assert val("x = urldecode('a+b');", "x") == "a b"
assert val("x = urldecode('%D8%B3%D9%84%D8%A7%D9%85');", "x") == "سلام"
assert val("x = urldecode(urlencode('q=تراز&x=1 2'));", "x") == "q=تراز&x=1 2"
expect_error("x = urldecode('a%2');")
expect_error("x = urldecode('a%zz');")
expect_error("x = urlencode(42);")
print("phase 264 urlcodec: all tests passed")
