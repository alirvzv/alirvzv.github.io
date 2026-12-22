#!/usr/bin/env python3
"""Phase 998 tests: dependencyaudit.  Risk: major 15, minor 5,
patch 2, prerelease 2, vulnerability 20 each, cap 100."""
from mr import run_source, EvalError


def run(src):
    env = run_source(src).env
    return env["md"], env["info"].data[0][0]


def field(info, name):
    return float(info[name][0, 0].real)


def expect_error(src):
    try:
        run_source(src)
    except EvalError:
        return
    raise AssertionError(f"expected EvalError: {src}")


md, info = run(
    "[md, info] = dependencyaudit({'numpy|1.26.0|2.0.0|0', "
    "'scipy|1.11.0|1.11.0|0'});")
assert field(info, "nTotal") == 2
assert field(info, "nMajor") == 1 and field(info, "nCurrent") == 1
assert field(info, "nOutdated") == 1
assert field(info, "riskScore") == 15
assert [r[0] for r in info["outdated"].data] == ["numpy"]
# minor 5 + patch 2 + one vulnerability 20 = 27.
md, info = run(
    "[md, info] = dependencyaudit({'a|1.2.0|1.3.0|0', "
    "'b|1.2.3|1.2.4|1'});")
assert field(info, "nMinor") == 1 and field(info, "nPatch") == 1
assert field(info, "nVulnerabilities") == 1
assert field(info, "riskScore") == 27
# Riskiest first in the table: b (22) before a (5).
assert md.index("| b |") < md.index("| a |")
# Prerelease of the same core is outdated; release ahead of a
# prerelease latest is 'ahead', not outdated.
md, info = run(
    "[md, info] = dependencyaudit({'a|1.0.0-alpha|1.0.0|0', "
    "'b|2.0.0|2.0.0-beta|0'});")
assert field(info, "nOutdated") == 1 and field(info, "nAhead") == 1
assert field(info, "riskScore") == 2
# 1.9.0 -> 1.10.0 is a minor bump, compared numerically.
md, info = run("[md, info] = dependencyaudit({'a|1.9.0|1.10.0'});")
assert field(info, "nMinor") == 1 and field(info, "riskScore") == 5
# Cap: five vulnerabilities alone would be 100 already.
md, info = run(
    "[md, info] = dependencyaudit({'a|1.0.0|2.0.0|9'});")
assert field(info, "riskScore") == 100
expect_error("[md, info] = dependencyaudit({'a|1.0|2.0.0'});")
expect_error("[md, info] = dependencyaudit({'a|1.0.0|2.0.0|-1'});")
expect_error(
    "[md, info] = dependencyaudit({'a|1.0.0|1.0.0', "
    "'a|1.0.0|1.0.0'});")
print("phase 998 dependencyaudit: all tests passed")
