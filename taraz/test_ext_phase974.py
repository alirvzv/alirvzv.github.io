#!/usr/bin/env python3
"""Phase 974 tests: entrypointgen exact text output."""
from mr import run_source, EvalError


def run(src):
    env = run_source(src).env
    return env["t"], env["info"].data[0][0]


def expect_error(src):
    try:
        run_source(src)
    except EvalError:
        return
    raise AssertionError(f"expected EvalError: {src}")


text, info = run(
    "[t, info] = entrypointgen({'taraz=mr:console_main', "
    "'taraz-doctor=taraz.doctor:main'});")
assert text == ("[console_scripts]\n"
                "taraz = mr:console_main\n"
                "taraz-doctor = taraz.doctor:main\n")
assert info["pyproject"] == (
    "[project.scripts]\n"
    'taraz = "mr:console_main"\n'
    'taraz-doctor = "taraz.doctor:main"\n')
assert float(info["nEntries"][0, 0].real) == 2
assert [r[0] for r in info["commands"].data] == [
    "taraz", "taraz-doctor"]
assert [r[0] for r in info["modules"].data] == [
    "mr", "taraz.doctor"]
# Sorting is by command regardless of input order.
text, _ = run("[t, info] = entrypointgen("
              "{'zeta=m:f', 'alpha=m:g'});")
assert text == "[console_scripts]\nalpha = m:g\nzeta = m:f\n"
expect_error("[t, info] = entrypointgen({'taraz=mr:main', 'taraz=mr:other'});")
expect_error("[t, info] = entrypointgen({'9bad=mr:main'});")
expect_error("[t, info] = entrypointgen({'taraz=mr-main'});")
expect_error("[t, info] = entrypointgen({'taraz=../mr:main'});")
expect_error("[t, info] = entrypointgen({'taraz=mr:main()'});")
expect_error("[t, info] = entrypointgen({});")
print("phase 974 entrypointgen: all tests passed")
