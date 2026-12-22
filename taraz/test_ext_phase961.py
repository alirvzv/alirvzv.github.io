#!/usr/bin/env python3
"""Phase 961 tests: versionbump.  Semver rules worked by hand."""
from mr import run_source, EvalError


def run(src):
    env = run_source(src).env
    return env["v"], env["info"].data[0][0]


def field(info, name):
    return float(info[name][0, 0].real)


def expect_error(src):
    try:
        run_source(src)
    except EvalError:
        return
    raise AssertionError(f"expected EvalError: {src}")


v, info = run("[v, info] = versionbump('1.61.0', 'minor');")
assert v == "1.62.0"
assert field(info, "major") == 1 and field(info, "minor") == 62
assert field(info, "patch") == 0 and field(info, "isBreaking") == 0
v, info = run("[v, info] = versionbump('1.61.3', 'major');")
assert v == "2.0.0" and field(info, "isBreaking") == 1
v, _ = run("[v, info] = versionbump('1.61.3', 'major', 2);")
assert v == "3.0.0"
v, _ = run("[v, info] = versionbump('1.61.3', 'patch', 5);")
assert v == "1.61.8"
# Prerelease and build metadata never survive a core bump.
v, _ = run("[v, info] = versionbump('1.2.3-alpha.1+build9', 'patch');")
assert v == "1.2.4"
# Prerelease increments: numeric tail, bare label, and none at all.
v, info = run("[v, info] = versionbump('2.0.0-alpha.1', 'prerelease');")
assert v == "2.0.0-alpha.2" and info["prerelease"] == "alpha.2"
v, _ = run("[v, info] = versionbump('2.0.0-rc', 'prerelease');")
assert v == "2.0.0-rc.1"
v, _ = run("[v, info] = versionbump('2.0.0', 'prerelease');")
assert v == "2.0.0-alpha.1"
# Release strips prerelease and build metadata.
v, _ = run("[v, info] = versionbump('2.0.0-rc.3+ci.7', 'release');")
assert v == "2.0.0"
expect_error("[v, info] = versionbump('1.61', 'minor');")
expect_error("[v, info] = versionbump('1.61.0', 'huge');")
expect_error("[v, info] = versionbump('1.61.0', 'minor', 0);")
expect_error("[v, info] = versionbump('01.61.0', 'minor');")
print("phase 961 versionbump: all tests passed")
