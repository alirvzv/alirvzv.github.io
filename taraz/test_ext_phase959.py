#!/usr/bin/env python3
"""Phase 959 tests: examplegallery.  Known-good help examples
pass, unknown names are reported, the batch cap is enforced."""
from mr import run_source, EvalError


def run(src):
    env = run_source(src).env
    return float(env["passed"][0, 0]), env["info"].data[0][0]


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


passed, info = run(
    "[passed, info] = examplegallery({'zeros', 'ones', 'eye'});")
assert passed == 3
assert cells(info, "status") == ["passed"] * 3
assert field(info, "passRate") == 1
assert field(info, "nFailed") == 0
# Mixed batch: one real example, one unknown name.
passed, info = run(
    "[passed, info] = examplegallery({'zeros', 'nosuchfn123'});")
assert passed == 1
assert cells(info, "status") == ["passed", "unknown"]
assert field(info, "passRate") == 0.5
assert cells(info, "errors")[1] != ""
# Single name as plain text.
passed, info = run("[passed, info] = examplegallery('zeros');")
assert passed == 1 and field(info, "n") == 1
# The gallery never runs its own example recursively.
passed, info = run("[passed, info] = examplegallery('examplegallery');")
assert passed == 0
assert cells(info, "status") == ["skipped"]
# Batch cap: 51 names are refused before anything runs.
many = ", ".join("'zeros'" for _ in range(51))
expect_error(f"[passed, info] = examplegallery({{{many}}});")
expect_error("[passed, info] = examplegallery({});")
print("phase 959 examplegallery: all tests passed")
