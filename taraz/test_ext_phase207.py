#!/usr/bin/env python3
"""Phase 207 tests: busday/busdate/isbusday.

2024-01-01 was a Monday (datenum 739252); Jan 5 Fri, 6 Sat, 8 Mon.
"""
import numpy as np

from mr import EvalError, run_source


def val(src, var):
    return run_source(src).env[var]


assert val("tf = isbusday(datenum(2024, 1, 1));", "tf")[0, 0]
assert val("tf = isbusday(datenum(2024, 1, 5));", "tf")[0, 0]
assert not val("tf = isbusday(datenum(2024, 1, 6));", "tf")[0, 0]
assert not val("tf = isbusday(datenum(2024, 1, 7));", "tf")[0, 0]
# A holiday Monday is not a business day.
assert not val("tf = isbusday(datenum(2024, 1, 8), datenum(2024, 1, 8));",
               "tf")[0, 0]
tf = val("tf = isbusday([datenum(2024,1,5) datenum(2024,1,6)]);", "tf")
assert tf.ravel().tolist() == [True, False]

# Friday + 1 business day = Monday 2024-01-08 = datenum 739259.
assert val("d = busday(datenum(2024, 1, 5), 1);", "d")[0, 0] == 739259
assert val("d = busday(datenum(2024, 1, 8), -1);", "d")[0, 0] == 739256
# Five business days from Monday Jan 1 lands Monday Jan 8.
assert val("d = busday(datenum(2024, 1, 1), 5);", "d")[0, 0] == 739259
# Offset 0 rolls a Saturday forward to Monday, keeps a business day.
assert val("d = busday(datenum(2024, 1, 6), 0);", "d")[0, 0] == 739259
assert val("d = busday(datenum(2024, 1, 5), 0);", "d")[0, 0] == 739256
# With Monday a holiday, Friday + 1 = Tuesday Jan 9.
d = val("d = busday(datenum(2024, 1, 5), 1, {'2024-01-08'});", "d")
assert d[0, 0] == 739260
# ISO text input.
assert val("d = busday('2024-01-05', 1);", "d")[0, 0] == 739259
# Vectorised offsets.
d = val("d = busday(datenum(2024, 1, 5), [1 2]);", "d")
assert np.allclose(d, [[739259, 739260]])

# Conventions on Saturday Jan 6.
assert val("d = busdate(datenum(2024, 1, 6), 'follow');", "d")[0, 0] \
    == 739259
assert val("d = busdate(datenum(2024, 1, 6), 'precede');", "d")[0, 0] \
    == 739256
assert val("d = busdate(datenum(2024, 1, 5), 'follow');", "d")[0, 0] \
    == 739256
# 2024-08-31 was a Saturday; modified-follow must stay in August,
# so it falls back to Friday Aug 30 instead of Monday Sep 2.
d = val("d = busdate(datenum(2024, 8, 31), 'modifiedfollow');", "d")
assert d[0, 0] == val("d = datenum(2024, 8, 30);", "d")[0, 0]
d = val("d = busdate(datenum(2024, 8, 31), 'follow');", "d")
assert d[0, 0] == val("d = datenum(2024, 9, 2);", "d")[0, 0]

for bad in ("busday(datenum(2024, 1, 5), 1.5);",
            "busdate(datenum(2024, 1, 6), 'sideways');",
            "busday('05/01/2024', 1);",
            "isbusday(nan);"):
    try:
        run_source(bad)
        raise AssertionError(f"expected EvalError: {bad}")
    except EvalError:
        pass

print("test_ext_phase207: all passed")
