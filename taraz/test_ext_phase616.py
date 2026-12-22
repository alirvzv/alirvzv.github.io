#!/usr/bin/env python3
"""Phase 616 tests: mustBe* validators, validateattributes,
narginchk/nargoutchk.  Expected pass/fail pairs are hand-chosen."""
from mr import run_source, EvalError


def ok(src):
    run_source(src)


def expect_error(src):
    try:
        run_source(src)
    except EvalError:
        return
    raise AssertionError(f"expected EvalError: {src}")


# Each validator: one passing and one failing hand-picked input.
pairs = [
    ("mustBePositive([1 2])", "mustBePositive([1 0])"),
    ("mustBePositive([])", "mustBePositive(NaN)"),
    ("mustBeNegative([-1])", "mustBeNegative([0])"),
    ("mustBeNonpositive([0 -2])", "mustBeNonpositive([1])"),
    ("mustBeNonnegative([0 2])", "mustBeNonnegative([-1])"),
    ("mustBeNonzero([1 -1])", "mustBeNonzero([1 0])"),
    ("mustBeInteger([1 2.0])", "mustBeInteger([1.5])"),
    ("mustBeInteger([])", "mustBeInteger(Inf)"),
    ("mustBeFinite([1 -2])", "mustBeFinite([1 Inf])"),
    ("mustBeFinite(1+2i)", "mustBeFinite(NaN)"),
    ("mustBeNonNan([1 Inf])", "mustBeNonNan([1 NaN])"),
    ("mustBeReal([1 2])", "mustBeReal(1+1i)"),
    ("mustBeNonempty(0)", "mustBeNonempty([])"),
    ("mustBeNonempty('')", None),  # '' is 0x0 char in MATLAB: skip below
    ("mustBeNumeric([1 2])", "mustBeNumeric(true)"),
    ("mustBeNumericOrLogical(true)", "mustBeNumericOrLogical('a')"),
    ("mustBeText('abc')", "mustBeText(3)"),
    ("mustBeText({'a', 'b'})", "mustBeText({1})"),
    ("mustBeTextScalar('abc')", "mustBeTextScalar({'a'})"),
    ("mustBeScalarOrEmpty(3)", "mustBeScalarOrEmpty([1 2])"),
    ("mustBeScalarOrEmpty([])", None),
    ("mustBeVector([1; 2])", "mustBeVector([1 2; 3 4])"),
    ("mustBeVector(3)", "mustBeVector([])"),
    ("mustBeNonmissing([1 2])", "mustBeNonmissing([1 NaN])"),
    ("mustBeGreaterThan([3 4], 2)", "mustBeGreaterThan([2 4], 2)"),
    ("mustBeLessThan([1 2], 3)", "mustBeLessThan([1 3], 3)"),
    ("mustBeGreaterThanOrEqual([2 3], 2)",
     "mustBeGreaterThanOrEqual([1 3], 2)"),
    ("mustBeLessThanOrEqual([1 2], 2)", "mustBeLessThanOrEqual([1 3], 2)"),
    ("mustBeInRange([1 2 3], 1, 3)", "mustBeInRange([1 4], 1, 3)"),
    ("mustBeInRange([2], 1, 3, 'exclude-lower', 'exclude-upper')",
     "mustBeInRange([1], 1, 3, 'exclude-lower')"),
    ("mustBeMember([1 3], [1 2 3])", "mustBeMember([4], [1 2 3])"),
    ("mustBeMember('b', {'a', 'b'})", "mustBeMember('c', {'a', 'b'})"),
    ("mustBeA(3, 'double')", "mustBeA(3, 'logical')"),
    ("mustBeA(true, {'double', 'logical'})", "mustBeA('a', 'numeric')"),
    ("mustBePositive('a')", None),  # placeholder replaced below
]
for good, bad in pairs:
    if good == "mustBeNonempty('')":
        expect_error(good)  # '' has numel 0
        continue
    if good == "mustBePositive('a')":
        expect_error(good)  # char is not numeric data
        continue
    ok(good + ";")
    if bad:
        expect_error(bad + ";")

# mustBeA with a user class and its superclass
cls = ("classdef Animal; properties; x = 1; end; end; "
       "classdef Dog < Animal; end; d = Dog(); ")
ok(cls + "mustBeA(d, 'Animal');")
ok(cls + "mustBeA(d, {'double', 'Dog'});")
expect_error(cls + "mustBeA(d, 'double');")

# validateattributes: class list, flags, valued attributes
ok("validateattributes([1 2; 3 4], {'double'}, {'positive', 'size', [2 2]});")
ok("validateattributes([1 2 3], {'double'}, {'row', 'numel', 3, '>=', 1});")
ok("validateattributes([1 2; 3 4], {'double'}, {'size', [NaN 2]});")
ok("validateattributes([1 3 5], {'double'}, {'increasing', 'odd'});")
ok("validateattributes([2 4], {'double'}, {'even', 'vector'});")
ok("validateattributes(diag([1 2]), {'double'}, {'diag', 'square'});")
ok("validateattributes('abc', {'char'}, {'nonempty', 'row'});")
ok("validateattributes([1 0], {'double', 'logical'}, {'binary'});")
ok("validateattributes(sparse([1 0]), {'double'}, {'sparse'});")
ok("validateattributes([1 2], {'double'}, {'positive'}, 1, 'x', 'f');")
expect_error("validateattributes([1 -2], {'double'}, {'positive'});")
expect_error("validateattributes([1 2], {'char'}, {'nonempty'});")
expect_error("validateattributes([1 2; 3 4], {'double'}, {'size', [2 3]});")
expect_error("validateattributes([1 3 2], {'double'}, {'increasing'});")
expect_error("validateattributes([1 2], {'double'}, {'bogus'});")
expect_error("validateattributes([1 2], {'double'}, {'size'});")
expect_error("validateattributes([1 2], {'double'}, {'<=', 1});")
expect_error("validateattributes([1 2; 3 4], {'double'}, {'vector'});")

# narginchk / nargoutchk inside user functions
ok("function y = f(x); narginchk(1, 2); y = x; end; r = f(3);")
expect_error(
    "function y = f(x); narginchk(2, 2); y = x; end; r = f(3);")
expect_error(
    "function y = f(x, z); narginchk(0, 1); y = x; end; r = f(3, 4);")
ok("function y = f(x); nargoutchk(0, 1); y = x; end; r = f(3);")
expect_error(
    "function [a, b] = f(x); nargoutchk(0, 1); a = x; b = x; end; "
    "[p, q] = f(3);")
expect_error("narginchk(0, 1);")  # script level: no caller function
print("phase 616 arguments2: all tests passed")
