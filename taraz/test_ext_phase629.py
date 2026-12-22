#!/usr/bin/env python3
"""Phase 629 tests: debugger introspection.  Breakpoints, frames
and call counts are hand-set."""
from mr import run_source, EvalError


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


bp = "dbstop in f at 3; dbstop in g at 7 if x>2; "
assert num(bp + "[t, info] = breakpointList(); x = info.Count;") == 2
assert val(bp + "[t, info] = breakpointList(); x = t(1).Function;") == "f"
assert num(bp + "[t, info] = breakpointList(); x = t(2).Line;") == 7
assert val(bp + "[t, info] = breakpointList(); x = t(2).Condition;") \
    == "x>2"
assert val(bp + "[t, info] = breakpointList(); x = t(1).Condition;") == ""
assert bool(val("dbstop if error; [t, info] = breakpointList(); "
                "x = info.StopOnError;")[0, 0]) is True
assert num("[t, info] = breakpointList(); x = info.Count;") == 0

# call stack inside nested calls: inner sees inner then outer
src = ("function y = inner(x); t = callStackInfo(); "
       "y = t(1).Function; end; "
       "function y = outer(x); y = inner(x); end; ")
assert val(src + "x = outer(1);") == "inner"
src2 = ("function y = inner(x); t = callStackInfo(); "
        "y = t(2).Function; end; "
        "function y = outer(x); y = inner(x); end; ")
assert val(src2 + "x = outer(1);") == "outer"
assert num("function y = f(a, b); t = callStackInfo(); "
           "y = t(1).NumInputs; end; x = f(1, 2);") == 2
assert num("t = callStackInfo(); x = numel(t);") == 0

# traceCalls: counts hand-known, profiler state preserved
tr = ("function y = g(x); y = x+1; end; "
      "function y = f(x); y = g(x) + g(x+1); end; "
      "[out, trace] = traceCalls(@f, 1); ")
assert num(tr + "x = out;") == 5  # g(1)+g(2) = 2+3
names = val(tr + "x = {trace.FunctionName};").data[0]
calls = val(tr + "x = [trace.NumCalls];").tolist()[0]
assert dict(zip(names, calls)) == {"f": 1.0, "g": 2.0}
# profile data from before the trace survives it
keep = ("function y = g(x); y = x+1; end; "
        "profile on; a = sqrt(4); profile off; "
        "[out, trace] = traceCalls(@g, 1); "
        "s = profileReport(); ")
assert num(keep + "x = s.FunctionCount;") == 1  # only sqrt recorded
assert val(keep + "x = s.TopFunction;") == "sqrt"
expect_error("[out, trace] = traceCalls(@() error('taraz:x', 'bad'));")

# debugInfo snapshot
assert num("s = debugInfo(); x = s.CallDepth;") == 0
assert num("dbstop in f at 1; s = debugInfo(); "
           "x = s.BreakpointCount;") == 1
assert val("try; error('taraz:bad', 'x'); catch; end; "
           "s = debugInfo(); x = s.LastErrorIdentifier;") == "taraz:bad"
assert val("warning('taraz:warn', 'careful'); s = debugInfo(); "
           "x = s.LastWarningIdentifier;") == "taraz:warn"
assert bool(val("profile on; s = debugInfo(); x = s.ProfileOn;")[0, 0])
print("phase 629 debugger2: all tests passed")
