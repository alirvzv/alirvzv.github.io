#!/usr/bin/env python3
"""Phase 626 tests: error handling.  Identifiers/messages are the
hand-thrown ones."""
from mr import run_source, EvalError

SRC = ("try; error('taraz:bad', 'oops %d', 5); catch ME; end; "
       "ME = addCause(ME, MException('taraz:root', 'root cause')); ")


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


report = val(SRC + "x = getReport(ME);")
assert "taraz:bad: oops 5" in report
assert "taraz:root: root cause" in report
basic = val(SRC + "x = getReport(ME, 'basic');")
assert "oops 5" in basic and "root cause" not in basic
expect_error(SRC + "x = getReport(ME, 'full');")
expect_error("x = getReport(3);")

# addCause appends, original untouched
assert num(SRC + "i = errorInfo(ME); x = i.CauseCount;") == 1
assert val(SRC + "i = errorInfo(ME); x = i.CauseIdentifiers{1};") == \
    "taraz:root"
assert val(SRC + "i = errorInfo(ME); x = i.Identifier;") == "taraz:bad"
assert val(SRC + "i = errorInfo(ME); x = i.Components{2};") == "bad"
two = SRC + "ME = addCause(ME, MException('taraz:deep', 'deeper')); "
assert num(two + "i = errorInfo(ME); x = i.CauseCount;") == 2

# exceptionChain flattens depth-first: self, root, deep
assert val(two + "t = exceptionChain(ME); x = {t.Identifier};").data == \
    [["taraz:bad", "taraz:root", "taraz:deep"]]
assert val(two + "t = exceptionChain(ME); x = [t.Depth];").tolist() == \
    [[0.0, 1.0, 1.0]]

# throwAsCaller preserves identifier and message
assert val(SRC + "try; throwAsCaller(ME); catch ME2; "
                 "x = ME2.identifier; end") == "taraz:bad"
assert val(SRC + "try; throwAsCaller(ME); catch ME2; "
                 "x = ME2.message; end") == "oops 5"

# tryCatch: success path, handler path, fallback value, no handler
assert num("[out, ME] = tryCatch(@() 6*7, @(ME) 0); x = out;") == 42
assert val("[out, ME] = tryCatch(@() 6*7, @(ME) 0); "
           "x = ME.identifier;") == ""
assert num("[out, ME] = tryCatch(@() error('taraz:x', 'bad'), "
           "@(ME) -1); x = out;") == -1
assert val("[out, ME] = tryCatch(@() error('taraz:x', 'bad'), "
           "@(ME) -1); x = ME.identifier;") == "taraz:x"
assert num("[out, ME] = tryCatch(@() error('taraz:x', 'bad'), 99); "
           "x = out;") == 99
assert val("[out, ME] = tryCatch(@() error('taraz:x', 'bad')); "
           "x = ME.message;") == "bad"
# handler receives the exception and can branch on it
assert num("[out, ME] = tryCatch(@() error('taraz:x', 'bad'), "
           "@(ME) strcmp(ME.identifier, 'taraz:x') * 5); x = out;") == 5
expect_error("x = tryCatch(3, @(ME) 0);")
print("phase 626 errorhandling: all tests passed")
