#!/usr/bin/env python3
"""Phase 976 tests: doctorcheck against the real environment."""
import platform
import sys

import numpy
import scipy

from mr import run_source, EvalError


def run(src):
    env = run_source(src).env
    return float(env["s"][0, 0].real), env["info"].data[0][0]


def expect_error(src):
    try:
        run_source(src)
    except EvalError:
        return
    raise AssertionError(f"expected EvalError: {src}")


score, info = run("[s, info] = doctorcheck();")
# python + numpy + scipy + temp-writable = 4, all pass here.
assert float(info["nChecks"][0, 0].real) == 4
assert float(info["nOk"][0, 0].real) == 4
assert float(info["nFail"][0, 0].real) == 0
assert score == 100.0
checks = [r[0] for r in info["checks"].data]
assert checks[0] == "python:ok:" + ".".join(
    str(v) for v in sys.version_info[:3])
assert checks[1] == f"numpy:ok:{numpy.__version__}"
assert checks[2] == f"scipy:ok:{scipy.__version__}"
assert checks[3].startswith("temp-writable:ok:")
assert info["numpy"] == numpy.__version__
assert info["scipy"] == scipy.__version__
assert info["platform"] == platform.system()
# A missing extra module fails one check: 4/5 -> 80.
score, info = run(
    "[s, info] = doctorcheck({'no_such_module_taraz_xyz'});")
assert float(info["nChecks"][0, 0].real) == 5
assert float(info["nFail"][0, 0].real) == 1
assert score == 80.0
assert [r[0] for r in info["checks"].data][-1] == \
    "no_such_module_taraz_xyz:FAIL:not importable"
# Naming an already-checked module does not double-count it.
score, info = run("[s, info] = doctorcheck({'numpy'});")
assert float(info["nChecks"][0, 0].real) == 4 and score == 100.0
expect_error("[s, info] = doctorcheck({'bad name'});")
expect_error("[s, info] = doctorcheck({'numpy'}, {'scipy'});")
print("phase 976 doctorcheck: all tests passed")
