#!/usr/bin/env python3
"""Phase 968 tests: deprecations.  Full lifecycle across versions:
active before since, deprecated in the window, removed after."""
from mr import run_source, EvalError


def run(src):
    env = run_source(src).env
    return env["msg"], env["info"].data[0][0]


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


run_source("deprecations('reset');")
msg, info = run(
    "[msg, info] = deprecations('add', 'oldfn', '1.60.0', "
    "'2.0.0', 'newfn');")
assert info["status"] == "deprecated"
assert info["since"] == "1.60.0" and info["removeIn"] == "2.0.0"
assert info["replacement"] == "newfn"
assert field(info, "nRegistered") == 1
assert "newfn" in msg
# Before since: still active.  In the window: deprecated.
# At removeIn: removed.  Unknown names report unknown.
_, info = run("[msg, info] = deprecations('check', 'oldfn', '1.59.0');")
assert info["status"] == "active"
_, info = run("[msg, info] = deprecations('check', 'oldfn', '1.61.0');")
assert info["status"] == "deprecated"
_, info = run("[msg, info] = deprecations('check', 'oldfn', '2.0.0');")
assert info["status"] == "removed"
_, info = run("[msg, info] = deprecations('check', 'otherfn', '1.61.0');")
assert info["status"] == "unknown"
# List and remove round-trip.
msg, info = run("[msg, info] = deprecations('list');")
assert cells(info, "names") == ["oldfn"] and "oldfn" in msg
_, info = run("[msg, info] = deprecations('remove', 'oldfn');")
assert field(info, "nRegistered") == 0
# removeIn must be strictly after since; duplicates are refused.
expect_error(
    "[msg, info] = deprecations('add', 'xfn', '2.0.0', '2.0.0');")
expect_error(
    "[msg, info] = deprecations('add', 'xfn', '2.0.0', '1.0.0');")
run_source("[msg, info] = deprecations('add', 'xfn', '1.0.0', '2.0.0');")
expect_error(
    "[msg, info] = deprecations('add', 'xfn', '1.0.0', '2.0.0');")
expect_error("[msg, info] = deprecations('frobnicate');")
run_source("deprecations('reset');")
print("phase 968 deprecations: all tests passed")
