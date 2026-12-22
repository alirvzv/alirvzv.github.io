#!/usr/bin/env python3
"""Phase 583 tests: stringarray. Hand-formatted strings."""
import numpy as np

from mr import run_source, EvalError


def val(src, var):
    return run_source(src).env[var]


def texts(src, var="x"):
    s = val(src, var)
    return [r[0] for r in s.data]


def expect_error(src):
    try:
        run_source(src)
    except EvalError:
        return
    raise AssertionError(f"expected EvalError: {src}")


# Numeric format + right pad to 6: '  1.50', ' 20.00'.
src = "[s, info] = stringarray([1.5; 20], 'Format', '%.2f', 'Pad', 6); x = s; "
assert texts(src) == ["  1.50", " 20.00"]
assert float(val(src + "y = info.maxLength;", "y")[0, 0]) == 6

# Default numeric %g, NaN missing.
src = "[s, info] = stringarray([1; NaN; 2.5]); x = s; "
assert texts(src) == ["1", None, "2.5"]
assert float(val(src + "y = info.missingCount;", "y")[0, 0]) == 1
src = "s = stringarray([1; NaN], 'MissingValue', 'n/a'); x = s; "
assert texts(src) == ["1", "n/a"]

# Char/cellstr, trim + title case.
src = "s = stringarray({'  hello world '; 'foo BAR'}, 'Trim', true, 'Case', 'title'); x = s; "
assert texts(src) == ["Hello World", "Foo Bar"]
src = "s = stringarray('abc', 'Case', 'upper'); x = s; "
assert texts(src) == ["ABC"]

# Left/center pad with custom char: 'ab' pad 5 left 'ab---',
# center gap 3 -> left 1 right 2 '-ab--'.
src = "s = stringarray({'ab'}, 'Pad', 5, 'Align', 'left', 'PadChar', '-'); x = s; "
assert texts(src) == ["ab---"]
src = "s = stringarray({'ab'}, 'Pad', 5, 'Align', 'center', 'PadChar', '-'); x = s; "
assert texts(src) == ["-ab--"]

# Logical and matrix shape preserved (column-major fill).
src = "s = stringarray([true false; false true]); x = s; "
s = val(src, "x")
assert s.data == [["true", "false"], ["false", "true"]]
src = "[s, info] = stringarray(['a' 'bb'; 'ccc' 'd']); x = info.lengths; "
# char matrix rows are 'a bb'?? char matrix literal pads rows; just
# check shape of lengths is 2x2 via cell input instead:
src = "[s, info] = stringarray({'a','bb';'ccc','d'}); x = info.lengths; "
assert np.array_equal(val(src, "x"),
                      np.array([[1, 2], [3, 1]], dtype=float))

# Categorical to string, undefined -> missing.
src = "s = stringarray(categorical({'red';'blue'})); x = s; "
assert texts(src) == ["red", "blue"]

expect_error("s = stringarray([1;2], 'Case', 'bogus');")
expect_error("s = stringarray([1;2], 'PadChar', 'xy');")
expect_error("s = stringarray([1;2], 'Format', 'plain');")
print("phase 583 stringarray: all tests passed")
