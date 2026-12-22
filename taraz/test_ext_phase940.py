#!/usr/bin/env python3
"""Phase 940 tests: snaptest.  Create/match/mismatch/update/ci
lifecycle in a temporary directory."""
import os
import tempfile

from mr import run_source, EvalError

DIR = tempfile.mkdtemp(prefix="taraz-snap-")


def run(src):
    env = run_source(src).env
    return bool(env["ok"][0, 0]), env["info"].data[0][0]


def field(info, name):
    return float(info[name][0, 0].real)


def expect_error(src):
    try:
        run_source(src)
    except EvalError:
        return
    raise AssertionError(f"expected EvalError: {src}")


def snap(name, value, extra=""):
    return run(
        f"[ok, info] = snaptest('{name}', {value}, "
        f"'Dir', '{DIR}'{extra});")


# First run creates, second matches.
ok, info = snap("mat", "[1 2; 3 4]")
assert ok and field(info, "created") == 1
assert field(info, "matched") == 1
assert os.path.isfile(os.path.join(DIR, "mat.snap"))
assert len(info["hash"]) == 64
assert info["hash"] == info["storedHash"]
ok, info = snap("mat", "[1 2; 3 4]")
assert ok and field(info, "created") == 0
assert field(info, "nDiff") == 0
assert field(info, "maxAbsDiff") == 0

# Mismatch: one element off by 95 at (2,2).
ok, info = snap("mat", "[1 2; 3 99]")
assert not ok and field(info, "matched") == 0
assert field(info, "nDiff") == 1
assert field(info, "maxAbsDiff") == 95
assert [float(v) for v in info["firstDiff"][0]] == [2, 2]
assert [[float(v) for v in r] for r in info["expected"]] \
    == [[1, 2], [3, 4]]
assert info["hash"] != info["storedHash"]

# Tolerance absorbs a 1e-4 wiggle at Tol 1e-3, not at Tol 0.
ok, info = snap("mat", "[1 2; 3 4.0001]", ", 'Tol', 1e-3")
assert ok and field(info, "nDiff") == 0
ok, info = snap("mat", "[1 2; 3 4.0001]")
assert not ok and field(info, "nDiff") == 1

# Update rewrites; the new value then matches.
ok, info = snap("mat", "[1 2; 3 99]", ", 'Update', 1")
assert ok and field(info, "updated") == 1
ok, info = snap("mat", "[1 2; 3 99]")
assert ok
ok, info = snap("mat", "[1 2; 3 4]")
assert not ok

# CI mode fails on a missing snapshot and writes nothing.
ok, info = snap("absent", "[1]", ", 'Mode', 'ci'")
assert not ok and field(info, "missing") == 1
assert not os.path.exists(os.path.join(DIR, "absent.snap"))

# Strings, cells and structs snapshot by canonical text.
ok, info = snap("txt", "'hello'")
assert ok and field(info, "created") == 1
ok, info = snap("txt", "'hello'")
assert ok
ok, info = snap("txt", "'bye'")
assert not ok and field(info, "nDiff") == 1
ok, info = snap("cell", "{[1 2], 'a'}")
assert ok
ok, info = snap("cell", "{[1 2], 'a'}")
assert ok
ok, info = snap("cell", "{[1 3], 'a'}")
assert not ok
ok, info = snap("st", "struct('a', 1, 'b', [2 3])")
assert ok
ok, info = snap("st", "struct('a', 1, 'b', [2 3])")
assert ok
ok, info = snap("st", "struct('a', 1, 'b', [2 4])")
assert not ok

expect_error(
    f"[ok, info] = snaptest('../evil', [1], 'Dir', '{DIR}');")
expect_error(
    f"[ok, info] = snaptest('x', [1], 'Dir', '{DIR}', "
    "'Mode', 'yolo');")
print("phase 940 snaptest: all tests passed")
