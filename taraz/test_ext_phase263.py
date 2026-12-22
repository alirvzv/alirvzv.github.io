#!/usr/bin/env python3
"""Phase 263 tests: base64. Hand-computed expected values."""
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

assert val("x = base64encode('hello');", "x") == "aGVsbG8="
assert val("x = base64encode('Man');", "x") == "TWFu"
assert val("x = base64encode('');", "x") == ""
assert val("x = base64decode('aGVsbG8=');", "x") == "hello"
assert val("x = base64decode('TWFu');", "x") == "Man"
# Byte-vector input: [72 105] = 'Hi'
assert val("x = base64encode([72 105]);", "x") == "SGk="
# URL-safe alphabet: bytes FB FF -> '+/8=' standard, '-_8=' url-safe.
assert val("x = base64encode([251 255]);", "x") == "+/8="
assert val("x = base64encode([251 255], true);", "x") == "-_8="
# Whitespace tolerated, missing padding repaired.
assert val("x = base64decode('aGVs bG8');", "x") == "hello"
# UTF-8 round trip (Persian).
assert val("x = base64decode(base64encode('سلام دنیا'));", "x") == "سلام دنیا"
expect_error("x = base64decode('aGVsbG8*');")
expect_error("x = base64decode('a');")
expect_error("x = base64encode([0 256]);")
expect_error("x = base64encode(3.5);")
print("phase 263 base64: all tests passed")
