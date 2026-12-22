#!/usr/bin/env python3
"""Phase 584 tests: cellstr2. Hand-cleaned cellstrs."""
import numpy as np

from mr import run_source, EvalError


def val(src, var):
    return run_source(src).env[var]


def texts(src, var="x"):
    return [r[0] for r in val(src, var).data]


def expect_error(src):
    try:
        run_source(src)
    except EvalError:
        return
    raise AssertionError(f"expected EvalError: {src}")


# Trim + unique + remove empty + alpha: {' b ','a','b',''} -> a(2), b(1)
src = ("[c, idx, info] = cellstr2({' b ';'a';'b';''}, 'Unique', true, "
       "'RemoveEmpty', true, 'Sort', 'alpha'); x = c; ")
assert texts(src) == ["a", "b"]
assert list(val(src + "y = idx;", "y").ravel()) == [2, 1]
assert float(val(src + "y = info.removedDuplicates;", "y")[0, 0]) == 1
assert float(val(src + "y = info.removedEmpty;", "y")[0, 0]) == 1
assert float(val(src + "y = info.uniqueCount;", "y")[0, 0]) == 2

# Case-insensitive unique keeps first spelling.
src = ("[c, idx] = cellstr2({'Apple';'apple';'APPLE';'banana'}, "
       "'Unique', true, 'CaseInsensitive', true); x = c; ")
assert texts(src) == ["Apple", "banana"]
assert list(val(src + "y = idx;", "y").ravel()) == [1, 4]

# Sort by length (stable), by frequency (desc, stable).
src = "c = cellstr2({'ccc';'a';'bb'}, 'Sort', 'length'); x = c; "
assert texts(src) == ["a", "bb", "ccc"]
src = "c = cellstr2({'b';'a';'b';'c';'a';'b'}, 'Sort', 'frequency', 'Unique', true); x = c; "
assert texts(src) == ["b", "a", "c"]

# No options: trim only, order and duplicates kept.
src = "[c, idx, info] = cellstr2({' x ';'x';''}); x = c; "
assert texts(src) == ["x", "x", ""]
assert float(val(src + "y = info.outputCount;", "y")[0, 0]) == 3
# Trim off keeps spaces.
src = "c = cellstr2({' x '}, 'Trim', false); x = c; "
assert texts(src) == [" x "]

# String array input.
src = "c = cellstr2([\"b\"; \"a\"; \"b\"], 'Unique', true, 'Sort', 'alpha'); x = c; "
assert texts(src) == ["a", "b"]

expect_error("c = cellstr2({1; 2});")
expect_error("c = cellstr2({'a'}, 'Sort', 'bogus');")
expect_error("c = cellstr2([\"a\"; strings(1,1)]);")
print("phase 584 cellstr2: all tests passed")
