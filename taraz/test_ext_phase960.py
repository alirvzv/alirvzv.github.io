#!/usr/bin/env python3
"""Phase 960 tests: changeloggen.  Section order and counts are
hand-derived from the Keep-a-Changelog layout."""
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


# Input order is fix-then-feat; output order is Added before Fixed.
md, info = run(
    "[md, info] = changeloggen({'fix: crash on empty', "
    "'feat: add solver', 'docs: guide', 'plain tweak'}, "
    "'1.62.0', '2026-12-22');")
assert md.startswith("## [1.62.0] - 2026-12-22")
assert md.index("### Added") < md.index("### Fixed")
assert "- add solver" in md and "- crash on empty" in md
assert field(info, "nEntries") == 4
assert field(info, "nAdded") == 1 and field(info, "nFixed") == 1
assert field(info, "nDocumentation") == 1
assert field(info, "nChanged") == 1  # the unprefixed entry
assert info["version"] == "1.62.0" and info["date"] == "2026-12-22"
# The ! marker routes to Breaking changes, listed first.
md, info = run(
    "[md, info] = changeloggen({'feat!: new API', 'fix: typo'});")
assert md.startswith("## [Unreleased]")
assert md.index("### Breaking changes") < md.index("### Fixed")
assert field(info, "nBreaking") == 1 and field(info, "nAdded") == 0
# Every standard prefix lands in its own section.
md, info = run(
    "[md, info] = changeloggen({'remove: old fn', "
    "'deprecate: older fn', 'security: patch hole', "
    "'change: faster loop'}, '2.0.0');")
assert field(info, "nRemoved") == 1
assert field(info, "nDeprecated") == 1
assert field(info, "nSecurity") == 1
assert field(info, "nChanged") == 1
expect_error("[md, info] = changeloggen({'feat: x'}, '1.62');")
expect_error(
    "[md, info] = changeloggen({'feat: x'}, '1.62.0', '2026-02-30');")
expect_error("[md, info] = changeloggen({});")
expect_error("[md, info] = changeloggen({'  '});")
print("phase 960 changeloggen: all tests passed")
