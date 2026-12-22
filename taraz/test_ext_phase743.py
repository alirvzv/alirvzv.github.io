#!/usr/bin/env python3
"""Phase 743 tests: chirplet. Known chirp-rate references."""
import numpy as np

from mr import run_source, EvalError


def expect_error(src):
    try:
        run_source(src)
    except EvalError:
        return
    raise AssertionError(f"expected EvalError: {src}")


# Chirp f(t) = 30 + 120 t Hz: rate 120 Hz/s, f(0) = 30.
r = run_source("t = (0:511)/512; x = cos(2*pi*(30*t + 60*t.^2));"
               "[recon, params, info] = chirplet(x, 512, 3);")
p = r.env["params"][0]
freq_at_centre, rate, centre = p[0], p[1], p[2]
assert abs(rate - 120.0) < 15.0, p
assert abs((freq_at_centre - rate * centre) - 30.0) < 8.0, p
assert float(r.env["info"].data[0][0]["relResidual"][0, 0]) < 0.6
# Pure tone: rate near zero, frequency at the tone.
r = run_source("t = (0:511)/512; x = cos(2*pi*50*t);"
               "[recon, params, info] = chirplet(x, 512, 1);")
p = r.env["params"][0]
assert abs(p[1]) < 15.0, p
assert abs(p[0] - 50.0) < 5.0, p
# Down-chirp: negative rate recovered.
r = run_source("t = (0:511)/512; x = cos(2*pi*(150*t - 60*t.^2));"
               "[recon, params, info] = chirplet(x, 512, 1);")
assert r.env["params"][0, 1] < -90.0, r.env["params"]
expect_error("[recon, params, info] = chirplet(ones(1, 128), 0);")
expect_error("[recon, params, info] = chirplet(ones(1, 128), 100, 0);")
print("phase 743 chirplet: all tests passed")
