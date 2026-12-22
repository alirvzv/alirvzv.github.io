#!/usr/bin/env python3
"""Phase 996 tests: licenseaudit.  Risk weights hand-applied:
runtime strong 50, runtime unknown 40, runtime weak 10,
dev strong/unknown 5."""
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
    "[md, info] = licenseaudit({'numpy|BSD-3-Clause|runtime', "
    "'scipy|BSD-3-Clause|runtime'});")
assert field(info, "nTotal") == 2
assert field(info, "nPermissive") == 2
assert field(info, "riskScore") == 0 and field(info, "blocked") == 0
assert [r[0] for r in info["flagged"].data] == []
# Runtime GPL blocks (50); dev GPL only warns (+5).
md, info = run(
    "[md, info] = licenseaudit({'core|GPL-3.0|runtime', "
    "'linter|GPL-3.0|dev', 'lib|MIT|runtime'});")
assert field(info, "nStrongCopyleft") == 2
assert field(info, "nPermissive") == 1
assert field(info, "riskScore") == 55
assert field(info, "blocked") == 1
assert [r[0] for r in info["flagged"].data] == ["core", "linter"]
# Unknown runtime license blocks at 40; weak runtime adds 10.
md, info = run(
    "[md, info] = licenseaudit({'mystery|FooBar-1.0|runtime', "
    "'codec|MPL-2.0|runtime'});")
assert field(info, "nUnknown") == 1
assert field(info, "nWeakCopyleft") == 1
assert field(info, "riskScore") == 50
assert field(info, "blocked") == 1
# Score caps at 100: three runtime GPLs would be 150.
md, info = run(
    "[md, info] = licenseaudit({'a|GPL-3.0|runtime', "
    "'b|AGPL-3.0|runtime', 'c|GPL-2.0|runtime'});")
assert field(info, "riskScore") == 100
# Alias normalisation.
md, info = run(
    "[md, info] = licenseaudit({'x|Apache 2.0|runtime'});")
assert field(info, "nPermissive") == 1
expect_error("[md, info] = licenseaudit({'a|MIT|prod'});")
expect_error(
    "[md, info] = licenseaudit({'a|MIT|runtime', "
    "'a|MIT|dev'});")
expect_error("[md, info] = licenseaudit({'a|MIT'});")
print("phase 996 licenseaudit: all tests passed")
