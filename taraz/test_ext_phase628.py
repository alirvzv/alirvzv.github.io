#!/usr/bin/env python3
"""Phase 628 tests: profiler analysis.  Call counts hand-counted:
f called twice, g four times (twice per f), sqrt once."""
from mr import run_source, EvalError

SRC = ("function y = g(x); y = x+1; end; "
       "function y = f(x); y = g(x) + g(x+1); end; "
       "function y = unused(x); y = x; end; "
       "profile on; a = f(1); b = f(2); c = sqrt(4); profile off; ")


def val(src, var="x"):
    return run_source(src).env[var]


def num(src):
    return float(val(src)[0, 0])


def expect_error(src):
    try:
        run_source(src)
    except EvalError:
        return
    raise AssertionError(f"expected EvalError: {src}")


assert num(SRC + "s = profileReport(); x = s.FunctionCount;") == 3
assert num(SRC + "s = profileReport(); x = s.TotalCalls;") == 7
# per-function call counts from the table, by name lookup; one run,
# because the table order is by measured self time
_it = run_source(SRC + "s = profileReport(); "
                       "names = {s.Table.FunctionName}; "
                       "calls = [s.Table.NumCalls];")
names = _it.env["names"].data[0]
calls = _it.env["calls"].tolist()[0]
assert dict(zip(names, calls)) == {"f": 2.0, "g": 4.0, "sqrt": 1.0}
# self percents sum to 100
assert abs(num(SRC + "s = profileReport(); "
                     "x = sum([s.Table.SelfPercent]);") - 100) < 1e-6

assert num(SRC + "t = hotspots(2); x = numel(t);") == 2
assert num(SRC + "t = hotspots(2); x = t(1).Rank;") == 1
assert abs(num(SRC + "t = hotspots(10); x = t(end).CumulativePercent;")
           - 100) < 1e-6
expect_error("t = hotspots(3);")  # no profile data

assert num(SRC + "gph = callGraph(); x = gph.NodeCount;") == 3
callers = val(SRC + "gph = callGraph(); x = {gph.Edges.Caller};").data[0]
callees = val(SRC + "gph = callGraph(); x = {gph.Edges.Callee};").data[0]
ecalls = val(SRC + "gph = callGraph(); x = [gph.Edges.NumCalls];") \
    .tolist()[0]
edges = {(a, b): n for a, b, n in zip(callers, callees, ecalls)}
assert edges[("<root>", "f")] == 2.0
assert edges[("f", "g")] == 4.0
assert edges[("<root>", "sqrt")] == 1.0

# benchmark distribution shape (times themselves are not asserted)
assert num("s = benchmark(@() sqrt(2), 'Repeats', 7); x = s.Repeats;") == 7
assert num("s = benchmark(@() sqrt(2), 'Repeats', 7); "
           "x = numel(s.Times);") == 7
assert bool(val("s = benchmark(@() sqrt(2), 'Repeats', 7); "
                "x = s.Min <= s.Median && s.Median <= s.Max;")[0, 0])
expect_error("s = benchmark(3);")
expect_error("s = benchmark(@() 1, 'Repeats', 0);")

# coverage: f and g ran, unused did not -> 2 of 3
assert num(SRC + "s = functionCoverage(); x = s.DefinedCount;") == 3
assert num(SRC + "s = functionCoverage(); x = s.CalledCount;") == 2
assert abs(num(SRC + "s = functionCoverage(); x = s.CoveragePercent;")
           - 200 / 3) < 1e-9
assert val(SRC + "s = functionCoverage(); x = s.Uncalled{1};") == "unused"
print("phase 628 profiler2: all tests passed")
