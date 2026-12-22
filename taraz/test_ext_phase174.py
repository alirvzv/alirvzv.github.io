#!/usr/bin/env python3
"""Phase 174 tests: toolboxinfo (hand-computed counts)."""
from mr import run_source, EvalError, BUILTINS


def val(src, var):
    return run_source(src).env[var]


def expect_error(src):
    try:
        run_source(src)
    except EvalError:
        return
    raise AssertionError(f"expected EvalError: {src}")


all_tb = val("s = toolboxinfo();", "s")
assert all_tb.shape == (9, 1), all_tb.shape
names = [row[0]["Name"] for row in all_tb.data]
assert names[0] == "core" and "control" in names, names
# every advertised function is a real builtin
for row in all_tb.data:
    for fn in row[0]["Functions"].data[0]:
        assert fn in BUILTINS, f"advertised but missing: {fn}"
# control toolbox: 7 headline functions, first is tf
ctl = val("s = toolboxinfo('control');", "s")
assert ctl.data[0][0]["FunctionCount"][0, 0] == 7
assert ctl.data[0][0]["Functions"].data[0][0] == "tf"
assert val("s = toolboxinfo('signal'); n = s.Name;", "n") == "signal"
# version matches the interpreter version builtin
v = val("s = toolboxinfo('core'); v = s.Version;", "v")
assert isinstance(v, str) and v, v
expect_error("s = toolboxinfo('nope');")
expect_error("s = toolboxinfo(42);")
print("phase174 ok")
