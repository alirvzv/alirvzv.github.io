#!/usr/bin/env python3
"""Phase 975 tests: selftestcmd residuals vs hand answers."""
import sys

import numpy as np

from mr import run_source, EvalError, VERSION


def run(src):
    env = run_source(src).env
    return float(env["p"][0, 0].real), env["info"].data[0][0]


def expect_error(src):
    try:
        run_source(src)
    except EvalError:
        return
    raise AssertionError(f"expected EvalError: {src}")


passed, info = run("[p, info] = selftestcmd();")
assert passed == 1
assert info["level"] == "full"
assert float(info["nChecks"][0, 0].real) == 6
assert float(info["nPassed"][0, 0].real) == 6
names = [r[0] for r in info["checks"].data]
assert names == ["linsolve", "fft-roundtrip", "eig-diag",
                 "sort", "matmul", "registry"]
res = np.asarray(info["residuals"], dtype=float).ravel()
assert res.shape == (6,) and np.all(res < 1e-9)
# Independent recomputation of the first residual.
x = np.linalg.solve(np.array([[2.0, 1.0], [1.0, 3.0]]),
                    np.array([5.0, 10.0]))
assert abs(res[0] - float(np.max(np.abs(x - [1.0, 3.0])))) < 1e-15
assert float(info["maxResidual"][0, 0].real) == float(res.max())
assert info["version"] == VERSION
assert info["python"] == ".".join(
    str(v) for v in sys.version_info[:3])
passed, info = run("[p, info] = selftestcmd('quick');")
assert passed == 1 and float(info["nChecks"][0, 0].real) == 3
assert [r[0] for r in info["checks"].data] == [
    "linsolve", "fft-roundtrip", "eig-diag"]
expect_error("[p, info] = selftestcmd('deep');")
expect_error("[p, info] = selftestcmd('full', 'extra');")
print("phase 975 selftestcmd: all tests passed")
