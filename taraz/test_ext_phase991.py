#!/usr/bin/env python3
"""Phase 991 tests: releasenotesgen."""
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
    "[md, info] = releasenotesgen({'highlight: solver', "
    "'fix: crash'}, '1.0.0-alpha.1', '2026-12-22');")
assert md.startswith("# یادداشت انتشار نسخهٔ 1.0.0-alpha.1")
assert "پیش‌نمایش" in md  # alpha warning
assert "- solver" in md and "- crash" in md
assert field(info, "nEntries") == 2
assert field(info, "nHighlight") == 1 and field(info, "nFix") == 1
assert field(info, "nBreaking") == 0
assert field(info, "upgradeRequired") == 0
assert field(info, "readingMinutes") == 1
assert info["version"] == "1.0.0-alpha.1"
assert info["date"] == "2026-12-22"
# Breaking entry raises the upgrade flag; stable version has
# no preview warning.
md, info = run(
    "[md, info] = releasenotesgen({'feat: api', "
    "'breaking: renamed solve', 'upgrade: rerun setup', "
    "'note: known limit'}, '1.0.0');")
assert "پیش‌نمایش" not in md
assert field(info, "upgradeRequired") == 1
assert field(info, "nFeature") == 1  # feat alias
assert field(info, "nBreaking") == 1 and field(info, "nUpgrade") == 1
assert field(info, "nNote") == 1 and field(info, "nEntries") == 4
assert info["date"] == ""
sections = [r[0] for r in info["sections"].data]
assert sections == ["قابلیت‌های تازه", "تغییرات شکننده",
                    "راهنمای ارتقا", "یادداشت‌ها"]
expect_error("[md, info] = releasenotesgen({'fix: x'}, '1.0.0');")
expect_error(
    "[md, info] = releasenotesgen({'bogus: x'}, '1.0.0');")
expect_error(
    "[md, info] = releasenotesgen({'no prefix'}, '1.0.0');")
expect_error(
    "[md, info] = releasenotesgen({'feat: x'}, 'v1');")
expect_error(
    "[md, info] = releasenotesgen({'feat: x'}, '1.0.0', "
    "'2026-02-30');")
print("phase 991 releasenotesgen: all tests passed")
