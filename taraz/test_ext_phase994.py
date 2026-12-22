#!/usr/bin/env python3
"""Phase 994 tests: roadmapgen.  Numeric version order puts
1.9.0 before 1.10.0; progress is the plain done fraction."""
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
    "[md, info] = roadmapgen({'991|release notes|done|1.0.0', "
    "'1000|certificate|planned|1.0.0', "
    "'995|contributing|done|1.0.0', "
    "'997|security scan|blocked|1.0.0'});")
assert field(info, "nTotal") == 4 and field(info, "nDone") == 2
assert field(info, "progressPct") == 50
assert field(info, "nPlanned") == 1 and field(info, "nBlocked") == 1
assert field(info, "nInProgress") == 0
# Same target: phase order, so blocked 997 precedes planned 1000
# and is the next milestone.
assert field(info, "nextPhase") == 997
assert info["nextTitle"] == "security scan"
assert info["nextTarget"] == "1.0.0"
assert [r[0] for r in info["blockedTitles"].data] == \
    ["security scan"]
assert "2 از 4" in md
# 1.9.0 sorts before 1.10.0 numerically, not lexically.
md, info = run(
    "[md, info] = roadmapgen({'2|later|planned|1.10.0', "
    "'1|sooner|in-progress|1.9.0'});")
assert md.index("sooner") < md.index("later")
assert field(info, "nextPhase") == 1
assert field(info, "progressPct") == 0
# All done: no next milestone.
md, info = run("[md, info] = roadmapgen({'1|only|done|0.1.0'});")
assert field(info, "progressPct") == 100
assert field(info, "nextPhase") == 0 and info["nextTitle"] == ""
expect_error(
    "[md, info] = roadmapgen({'1|a|done|1.0.0', "
    "'1|b|done|1.0.0'});")
expect_error("[md, info] = roadmapgen({'1|a|waiting|1.0.0'});")
expect_error("[md, info] = roadmapgen({'0|a|done|1.0.0'});")
expect_error("[md, info] = roadmapgen({'1|a|done|soon'});")
print("phase 994 roadmapgen: all tests passed")
