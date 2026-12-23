#!/usr/bin/env python3
"""Plan-2 step 28 guard: MATLAB min/max forms.

Differential probing against the MathWorks min/max references
found the reduction half missing: min([NaN 1]) returned NaN
(MATLAB's default is 'omitnan', so 1), [m, i] = min(v) and
min(A, [], dim) errored, min([]) leaked a numpy error, and a
complex extremum was picked lexicographically (min([3+4i
1+10i]) gave 1+10i) instead of by magnitude then phase
(MathWorks' own example min([-2+2i 4+i -1-3i]) is -2+2i).
The D02 deviation stays: no dim means the global extremum.
"""
import math

import aot
from mr import run_source


def val(src, name="x"):
    return run_source(src).env[name]


def scalar(src):
    return float(val(src).ravel()[0])


# omitnan is the default; includenan propagates, index at the NaN.
assert scalar("x = min([0/0 1]);") == 1.0
assert scalar("x = max([1 0/0]);") == 1.0
assert math.isnan(scalar("x = min([0/0 1], [], 'includenan');"))
assert scalar("[m, i] = min([0/0 1], [], 'includenan'); x = i;") == 1.0
assert math.isnan(scalar("x = min([0/0 0/0]);"))
assert scalar("[m, i] = min([0/0 0/0]); x = i;") == 1.0

# [M, I]: first occurrence on ties, NaN skipped for the index too.
assert scalar("[m, i] = min([3 1 1]); x = m * 10 + i;") == 12.0
assert scalar("[m, i] = max([0/0 5 5]); x = m * 10 + i;") == 52.0

# dim / vecdim / 'all', with per-column indices.
assert val("A = [0/0 2; 1 0/0]; x = min(A, [], 1);").tolist() == [[1.0, 2.0]]
assert val("A = [0/0 2; 1 0/0]; x = min(A, [], 2);").tolist() == [[2.0], [1.0]]
assert val("[B, I] = min([3 1; 2 4], [], 1); x = I;").tolist() == [[2.0, 1.0]]
assert scalar("[m, i] = min([1 2; 3 4], [], 'all'); x = m * 10 + i;") == 11.0
assert scalar("[m, i] = min([1 2; 3 4], [], [1 2]); x = m * 10 + i;") == 11.0
assert scalar("A = ones(2,2,2); A(2,1,2) = 0; B = min(A, [], 3);"
              " x = B(2,1) + B(1,1) * 10;") == 10.0

# D02 stays: no dim is the global extremum, linear index.
assert scalar("x = min([1 2; 3 4]);") == 1.0
assert scalar("[m, i] = min([4 2; 3 1]); x = m * 10 + i;") == 14.0

# Complex: magnitude first, then phase (MathWorks example).
assert val("x = min([-2+2i 4+i -1-3i]);").ravel()[0] == -2 + 2j
assert val("x = min([-1 1i 1 -1i]);").ravel()[0] == -1j
assert val("x = max([-1 1i 1 -1i]);").ravel()[0] == -1 + 0j
assert scalar("x = min([-3 1], [], 'ComparisonMethod', 'abs');") == 1.0
assert scalar("x = min([-3 1], [], 'ComparisonMethod', 'real');") == -3.0

# Element-wise, with and without the NaN flag; char compares.
assert val("x = min([0/0 2], [1 0/0]);").tolist() == [[1.0, 2.0]]
assert scalar("B = min([0/0 2], [1 0/0], 'includenan');"
              " x = sum(isnan(B));") == 2.0
assert math.isnan(scalar("x = min(0/0, 1, 'includenan');"))
assert val("x = min('cba');") == "a"
assert val("x = min('b', 'a');") == "a"
assert val("x = max('b', 'a');") == "b"

# Empty stays empty, same shape, no numpy error leaks.
assert scalar("x = numel(min([]));") == 0.0
assert scalar("B = min(zeros(0, 3)); x = size(B,1) * 10 + size(B,2);") == 3.0
assert scalar("B = min(zeros(0, 3), [], 1);"
              " x = size(B,1) * 10 + size(B,2);") == 3.0

# Logical keeps its type; arity is MATLAB's.
assert val("x = min(true);").dtype == bool
assert scalar("x = nargout(@min);") == 2.0

# Compiled scalar min/max already omit NaN (fmin/fmax); the
# includenan form falls back and still propagates.
value, path = aot.run_aot("x = min(0/0, 1);", "x", use_cache=False)
assert path == "compiled" and value == 1.0, (value, path)
value, path = aot.run_aot("x = min(0/0, 1, 'includenan');", "x",
                          use_cache=False)
assert math.isnan(value), (value, path)

print("minmax guard ok: omitnan default, [M,I], dim/vecdim/all, "
      "complex magnitude, empty, D02 global kept")
