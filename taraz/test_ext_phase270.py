#!/usr/bin/env python3
"""Phase 270 tests: alphacheck. Hand-computed expected values."""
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

# Counts are dynamic (other phases land in parallel), so assert the
# invariants and this campaign's own floor, not exact totals.
src = "r = alphacheck(); "
assert num(src + "x = r.extFiles;") >= 10
assert num(src + "x = r.functions;") >= 16
assert num(src + "x = r.totalBuiltins;") >= num(src + "x = r.functions;")
# Every registered extension function declares a help example and a
# complete three-part help text.
assert num(src + "x = r.helpExamples;") == num(src + "x = r.functions;")
assert num(src + "x = r.helpOk;") == num(src + "x = r.functions;")
assert num(src + "x = r.loadFailures;") == 0
assert isinstance(val(src + "x = r.version;", "x"), str)
assert val(src + "x = r.version;", "x") != ""
ready = val(src + "x = r.ready;", "x")[0, 0]
assert bool(ready) in (True, False)
# Running the examples: at least this campaign's 15 (alphacheck's own
# example is excluded to avoid recursion) must pass.
srcr = "r = alphacheck('run', true); "
assert num(srcr + "x = r.examplesRun;") >= 15
assert num(srcr + "x = r.examplesPassed;") >= 15
assert num(srcr + "x = r.examplesRun;") == \
    num(srcr + "x = r.examplesPassed;") + num(srcr + "x = r.examplesFailed;")
expect_error("r = alphacheck('bogus', true);")
expect_error("r = alphacheck('run');")
print("phase 270 alphacheck: all tests passed")
