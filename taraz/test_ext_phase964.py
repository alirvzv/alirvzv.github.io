#!/usr/bin/env python3
"""Phase 964 tests: errcatalog.  Lookup by key, MATLAB id and
substring; the full catalogue has twelve entries."""
from mr import run_source, EvalError


def run(src):
    env = run_source(src).env
    return env["t"], env["info"].data[0][0]


def field(info, name):
    return float(info[name][0, 0].real)


def cells(info, name):
    return [row[0] for row in info[name].data]


def expect_error(src):
    try:
        run_source(src)
    except EvalError:
        return
    raise AssertionError(f"expected EvalError: {src}")


t, info = run("[t, info] = errcatalog('index');")
assert field(info, "nMatches") == 1
assert cells(info, "keys") == ["index"]
assert "MATLAB:badsubscript" in t
assert "علت:" in t and "درمان:" in t
# MATLAB identifier lookup is case-insensitive.
t, info = run("[t, info] = errcatalog('matlab:dimagree');")
assert cells(info, "keys") == ["dimension"]
# Substring lookup finds the dimension entry alone.
t, info = run("[t, info] = errcatalog('dim');")
assert cells(info, "keys") == ["dimension"]
# No argument: the whole catalogue, twelve families.
t, info = run("[t, info] = errcatalog();")
assert field(info, "nMatches") == 12
assert field(info, "nCatalog") == 12
assert len(cells(info, "keys")) == 12
assert t.count("درمان:") == 12
expect_error("[t, info] = errcatalog('nosucherror123');")
expect_error("[t, info] = errcatalog(3);")
print("phase 964 errcatalog: all tests passed")
