#!/usr/bin/env python3
"""Phase 969 tests: releasechecklist.  Three of twelve is 25
percent; ready only when nothing is missing."""
from mr import run_source, EvalError


def run(src):
    env = run_source(src).env
    return float(env["pct"][0, 0]), env["info"].data[0][0]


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


pct, info = run(
    "[pct, info] = releasechecklist({'tests', 'docs', 'changelog'});")
assert pct == 25
assert field(info, "nDone") == 3 and field(info, "nTotal") == 12
assert field(info, "ready") == 0
assert len(cells(info, "missing")) == 9
assert "version" in cells(info, "missing")
assert "tests" not in cells(info, "missing")
# All twelve canonical items: 100 percent and ready.
all_keys = ("{'tests', 'docs', 'changelog', 'version', 'wheel', "
            "'install', 'license', 'readme', 'examples', 'compat', "
            "'backup', 'tag'}")
pct, info = run(f"[pct, info] = releasechecklist({all_keys});")
assert pct == 100 and field(info, "ready") == 1
assert cells(info, "missing") == []
# Nothing done yet.
pct, info = run("[pct, info] = releasechecklist({});")
assert pct == 0 and field(info, "nDone") == 0
# Custom list with a done mask: two of three.
pct, info = run(
    "[pct, info] = releasechecklist({'build', 'sign', 'ship'}, "
    "[1 0 1]);")
assert abs(pct - 200.0 / 3) < 1e-9
assert cells(info, "missing") == ["sign"]
assert field(info, "ready") == 0
pct, info = run(
    "[pct, info] = releasechecklist({'build', 'sign'}, [1; 1]);")
assert pct == 100 and field(info, "ready") == 1
expect_error("[pct, info] = releasechecklist({'tests', 'bogus'});")
expect_error("[pct, info] = releasechecklist({'tests', 'tests'});")
expect_error(
    "[pct, info] = releasechecklist({'a', 'b'}, [1 2]);")
expect_error(
    "[pct, info] = releasechecklist({'a', 'b'}, [1]);")
print("phase 969 releasechecklist: all tests passed")
