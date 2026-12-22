#!/usr/bin/env python3
"""Phase 216 tests: kmcurve and logrank."""
import math

import numpy as np

from mr import run_source, EvalError


def expect_error(src):
    try:
        run_source(src)
    except EvalError:
        return
    raise AssertionError(f"expected EvalError: {src}")


# KM by hand: events at 1 (r=4), 2 (r=3), censored 3, event 4 (r=1).
it = run_source("[t, S, lo, hi, stats] = kmcurve([1;2;3;4], "
                "[1;1;0;1]); med = stats.median; "
                "nev = stats.events; ncen = stats.censored;")
assert np.allclose(it.env["t"].ravel(), [0, 1, 2, 4])
assert np.allclose(it.env["S"].ravel(), [1, 0.75, 0.5, 0])
assert it.env["med"][0, 0] == 2
assert it.env["nev"][0, 0] == 3 and it.env["ncen"][0, 0] == 1
# Greenwood log-log interval at t=1: sum = 1/(4*3), S = 0.75.
se = math.sqrt(1 / 12) / abs(math.log(0.75))
z = 1.959963984540054
assert abs(it.env["lo"][1, 0] - 0.75 ** math.exp(z * se)) < 1e-9
assert abs(it.env["hi"][1, 0] - 0.75 ** math.exp(-z * se)) < 1e-9
assert np.all(it.env["lo"] <= it.env["S"] + 1e-12)
assert np.all(it.env["S"] <= it.env["hi"] + 1e-12)

# No censoring: S steps 3/4, 1/2, 1/4, 0.
it = run_source("[t, S] = kmcurve([1;2;3;4], [1;1;1;1]);")
assert np.allclose(it.env["S"].ravel(), [1, 0.75, 0.5, 0.25, 0])

# Tied event times: two events at t=1 out of 4 at risk -> S=0.5.
it = run_source("[t, S] = kmcurve([1;1;2;3], [1;1;0;1]);")
assert np.allclose(it.env["t"].ravel(), [0, 1, 3])
assert np.allclose(it.env["S"].ravel(), [1, 0.5, 0])

# All censored: curve stays at 1, median undefined.
it = run_source("[t, S, lo, hi, stats] = kmcurve([1;2], [0;0]); "
                "med = stats.median;")
assert np.allclose(it.env["S"].ravel(), [1])
assert np.isnan(it.env["med"][0, 0])

# Logrank by hand (see derivation): O1=3, E1=1.15, var=0.6775,
# chi2 = 1.85^2 / 0.6775.
it = run_source("[p, chi2, stats] = logrank([1;2;3], [1;1;1], "
                "[4;5;6], [1;1;1]); obs = stats.observed; "
                "expv = stats.expected; var = stats.variance;")
assert np.allclose(it.env["obs"].ravel(), [3, 3])
assert np.allclose(it.env["expv"].ravel(), [1.15, 4.85])
assert abs(it.env["var"][0, 0] - 0.6775) < 1e-12
chi2 = 1.85 ** 2 / 0.6775
assert abs(it.env["chi2"][0, 0] - chi2) < 1e-10
assert abs(it.env["p"][0, 0]
           - math.erfc(math.sqrt(chi2 / 2))) < 1e-12

# Grouped form agrees with the four-argument form.
it2 = run_source("[p, chi2] = logrank([1;2;3;4;5;6], "
                 "[1;1;1;1;1;1], [1;1;1;2;2;2]);")
assert abs(it2.env["chi2"][0, 0] - chi2) < 1e-10

# Identical groups: chi2 = 0, p = 1.
it = run_source("[p, chi2] = logrank([1;2;3], [1;0;1], "
                "[1;2;3], [1;0;1]);")
assert abs(it.env["chi2"][0, 0]) < 1e-12
assert abs(it.env["p"][0, 0] - 1) < 1e-12

expect_error("[t, S] = kmcurve([1;2], [1;2]);")       # event not 0/1
expect_error("[t, S] = kmcurve([-1;2], [1;1]);")      # negative time
expect_error("[t, S] = kmcurve([1;2;3], [1;1]);")     # length mismatch
expect_error("[p, c] = logrank([1;2], [0;0], [3;4], [0;0]);")
expect_error("[p, c] = logrank([1;2;3], [1;1;1], [1;2;3]);")

print("phase 216: all tests passed")
