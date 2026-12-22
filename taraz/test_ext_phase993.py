#!/usr/bin/env python3
"""Phase 993 tests: knownlimitsgen, worst-first ordering."""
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
    "[md, info] = knownlimitsgen({'plot|low|no 3D view|-', "
    "'solver|critical|wrong answer on singular input|check rank', "
    "'io|medium|no xlsx write|use csv'});")
assert field(info, "nTotal") == 3
assert field(info, "nCritical") == 1 and field(info, "nLow") == 1
assert field(info, "nMedium") == 1 and field(info, "nHigh") == 0
assert field(info, "nWithWorkaround") == 2
assert field(info, "nWithoutWorkaround") == 1
assert info["worstSeverity"] == "critical"
areas = [r[0] for r in info["areas"].data]
assert areas == ["solver", "io", "plot"]  # critical, medium, low
assert md.index("solver") < md.index("plot")
assert "بحرانی" in md
# Same severity: alphabetical by area.
md, info = run(
    "[md, info] = knownlimitsgen({'zeta|high|b limit|w', "
    "'alpha|high|a limit|none'});")
areas = [r[0] for r in info["areas"].data]
assert areas == ["alpha", "zeta"]
assert field(info, "nWithoutWorkaround") == 1  # 'none' counts
assert info["worstSeverity"] == "high"
expect_error("[md, info] = knownlimitsgen({'a|huge|d|w'});")
expect_error("[md, info] = knownlimitsgen({'a|low|d'});")
expect_error(
    "[md, info] = knownlimitsgen({'a|low|same|w', "
    "'b|low|same|w'});")
expect_error("[md, info] = knownlimitsgen({});")
print("phase 993 knownlimitsgen: all tests passed")
