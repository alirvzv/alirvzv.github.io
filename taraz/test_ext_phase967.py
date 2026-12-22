#!/usr/bin/env python3
"""Phase 967 tests: apistability.  Set differences and the semver
recommendation worked by hand."""
from mr import run_source, EvalError


def run(src):
    env = run_source(src).env
    return env["bump"], env["info"].data[0][0]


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


# c removed, d added: breaking, major, kept share 2 of 3.
bump, info = run(
    "[bump, info] = apistability({'a', 'b', 'c'}, {'a', 'b', 'd'});")
assert bump == "major"
assert cells(info, "removed") == ["c"]
assert cells(info, "added") == ["d"]
assert cells(info, "kept") == ["a", "b"]
assert field(info, "breaking") == 1
assert abs(field(info, "score") - 200.0 / 3) < 1e-9
# Pure addition: minor, nothing breaking, full stability.
bump, info = run("[bump, info] = apistability({'a'}, {'a', 'b'});")
assert bump == "minor"
assert field(info, "breaking") == 0
assert field(info, "score") == 100
# Identical surfaces: patch.
bump, info = run(
    "[bump, info] = apistability({'a', 'b'}, {'b', 'a'});")
assert bump == "patch"
assert field(info, "nRemoved") == 0 and field(info, "nAdded") == 0
# Empty old surface: everything is an addition, score 100.
bump, info = run("[bump, info] = apistability({}, {'a'});")
assert bump == "minor" and field(info, "score") == 100
expect_error("[bump, info] = apistability({'a', 'a'}, {'a'});")
expect_error("[bump, info] = apistability({'a'}, {'a', 'a'});")
print("phase 967 apistability: all tests passed")
