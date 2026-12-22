#!/usr/bin/env python3
"""Phase 643 tests: readability. Every index hand-computed."""
import math

from mr import run_source, EvalError


def val(src, var):
    return run_source(src).env[var]


def num(src, var="x"):
    return float(val(src, var)[0, 0])


def expect_error(src):
    try:
        run_source(src)
    except EvalError:
        return
    raise AssertionError(f"expected EvalError: {src}")

# 'The cat sat. The dog ran.': W=6, S=2, syllables=6, chars=18,
# letters=18, polysyllabic=0, long words=0.  ASL=3, ASW=1.
src = "[ease, grade, info] = readability('The cat sat. The dog ran.'); "
assert abs(num(src + "x = ease;")
           - (206.835 - 1.015 * 3 - 84.6)) < 1e-9          # 119.19
assert abs(num(src + "x = info.fleschKincaidGrade;")
           - (0.39 * 3 + 11.8 - 15.59)) < 1e-9             # -2.62
assert num(src + "x = grade;") == 0                        # clamped
assert abs(num(src + "x = info.smog;") - 3.1291) < 1e-9
# Coleman-Liau: L=300, S=100/3.
assert abs(num(src + "x = info.colemanLiau;")
           - (0.0588 * 300 - 0.296 * (100 / 3) - 15.8)) < 1e-9
assert abs(num(src + "x = info.ari;")
           - (4.71 * 3 + 0.5 * 3 - 21.43)) < 1e-9          # -5.8
assert abs(num(src + "x = info.gunningFog;") - 1.2) < 1e-9
assert abs(num(src + "x = info.lix;") - 3) < 1e-9
assert num(src + "x = info.words;") == 6
assert num(src + "x = info.sentences;") == 2
assert num(src + "x = info.syllables;") == 6
assert val(src + "x = info.level;", "x") == "very easy"
assert num(src + "x = info.latinRatio;") == 1
# Dense academic text scores far harder than the primer text.
hard = ("[ease, grade, info] = readability('The epistemological "
        "ramifications of institutional bureaucratization "
        "necessitate comprehensive interdisciplinary "
        "investigation.'); ")
assert num(hard + "x = ease;") < 30
assert num(hard + "x = grade;") > 12
assert num(hard + "x = info.polysyllabicWords;") >= 5
# Persian text: latinRatio 0 flags the estimate.
srcfa = "[ease, grade, info] = readability('گربه روی بام نشست. سگ " \
        "در حیاط دوید.'); "
assert num(srcfa + "x = info.latinRatio;") == 0
assert num(srcfa + "x = info.words;") == 8
expect_error("[e, g] = readability('');")
expect_error("[e, g] = readability(42);")
print("phase 643 readability: all tests passed")
