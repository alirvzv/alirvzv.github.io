#!/usr/bin/env python3
"""Phase 741 tests: vmd. Two-tone centre-frequency reference."""
import numpy as np

from mr import run_source, EvalError


def expect_error(src):
    try:
        run_source(src)
    except EvalError:
        return
    raise AssertionError(f"expected EvalError: {src}")


t = np.arange(512) / 512
slow = np.cos(2 * np.pi * 10 * t)
fast = 0.5 * np.cos(2 * np.pi * 60 * t)
r = run_source("t = (0:511)/512; x = cos(2*pi*10*t) + 0.5*cos(2*pi*60*t);"
               "[modes, centerFreqs, info] = vmd(x, 2, 2000, 512);")
cf = r.env["centerFreqs"].ravel()
assert abs(cf[0] - 10.0) < 0.5 and abs(cf[1] - 60.0) < 0.5, cf
modes = r.env["modes"]
assert abs(np.corrcoef(modes[0], slow)[0, 1]) > 0.99
assert abs(np.corrcoef(modes[1], fast)[0, 1]) > 0.99
assert np.linalg.norm(modes.sum(axis=0) - (slow + fast)) < 1e-6
assert float(r.env["info"].data[0][0]["relResidual"][0, 0]) < 1e-6
# Three tones, default alpha.
r = run_source("t = (0:511)/512;"
               "x = cos(2*pi*5*t) + cos(2*pi*40*t) + cos(2*pi*120*t);"
               "[modes, centerFreqs, info] = vmd(x, 3, 2000, 512);")
cf = r.env["centerFreqs"].ravel()
assert np.allclose(cf, [5, 40, 120], atol=1.0), cf
expect_error("[m, c, info] = vmd(ones(1, 64), 0);")
expect_error("[m, c, info] = vmd(ones(1, 64), 2, -5);")
print("phase 741 vmd: all tests passed")
