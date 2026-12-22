#!/usr/bin/env python3
"""Phase 265 tests: semver. Hand-computed expected values."""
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

src = "v = semverparse('1.2.3-rc.1+build5'); "
assert num(src + "x = v.major;") == 1
assert num(src + "x = v.minor;") == 2
assert num(src + "x = v.patch;") == 3
assert val(src + "x = v.prerelease;", "x") == "rc.1"
assert val(src + "x = v.build;", "x") == "build5"
assert bool(val(src + "x = v.isPrerelease;", "x")[0, 0]) is True
assert num("x = semvercmp('1.2.3', '1.2.3');") == 0
assert num("x = semvercmp('2.0.0', '1.9.9');") == 1
assert num("x = semvercmp('1.0.0-alpha', '1.0.0');") == -1
# Build metadata ignored for precedence.
assert num("x = semvercmp('1.0.0+build1', '1.0.0+build2');") == 0
# The precedence chain from semver.org section 11.
chain = ["1.0.0-alpha", "1.0.0-alpha.1", "1.0.0-alpha.beta",
         "1.0.0-beta", "1.0.0-beta.2", "1.0.0-beta.11",
         "1.0.0-rc.1", "1.0.0"]
for lo, hi in zip(chain, chain[1:]):
    assert num(f"x = semvercmp('{lo}', '{hi}');") == -1, (lo, hi)
    assert num(f"x = semvercmp('{hi}', '{lo}');") == 1, (hi, lo)
assert bool(val("x = semvervalid('2.0.0');", "x")[0, 0]) is True
assert bool(val("x = semvervalid('1.02.3');", "x")[0, 0]) is False
assert bool(val("x = semvervalid('1.2');", "x")[0, 0]) is False
expect_error("v = semverparse('1.02.3');")
expect_error("x = semvercmp('1.2.3', 'v1.2.3');")
expect_error("x = semvervalid(123);")
print("phase 265 semver: all tests passed")
