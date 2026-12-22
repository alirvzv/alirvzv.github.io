#!/usr/bin/env python3
"""Phase 460 tests: simopt2. Hand-computed Rinott sizing and OCBA."""
import math
from statistics import NormalDist

from mr import run_source, EvalError


def expect_error(src):
    try:
        run_source(src)
    except EvalError:
        return
    raise AssertionError(f"expected EvalError: {src}")

# X rows [9 11] and [6 8]: means 10 and 7, sds sqrt(2) each, n0 = 2.
# delta = 1, alpha = 0.05, k = 2: h = t(0.95, df=1) = 6.3138.
# Required total per system: ceil((6.3138*sqrt(2)/1)^2) = ceil(79.72)
# = 80, so 78 additional each. OCBA with budget 100: the two weights
# are equal ((sqrt2/3)^2 for the loser, matching for the best), so
# the split is 50/50. PCS = Phi(3/sqrt(2/2+2/2)) = Phi(2.1213).
src = ("[b, t, s] = simopt2([9 11; 6 8], 'max', 1, 0.05, 100); "
       "x = [s.pcs s.bonferroniT s.totalAdditionalNeeded];")
r = run_source(src)
assert float(r.env["b"][0, 0]) == 1
t = r.env["t"]
assert list(t[:, 0]) == [10, 7]
assert abs(t[0, 1] - math.sqrt(2)) < 1e-12
assert list(t[:, 2]) == [80, 80]                   # required total
assert list(t[:, 3]) == [78, 78]                   # additional needed
assert list(t[:, 4]) == [50, 50]                   # OCBA allocation
x = r.env["x"].ravel()
assert abs(x[0] - NormalDist().cdf(3 / math.sqrt(2))) < 1e-9
assert abs(x[1] - 6.313751514800932) < 1e-9
assert x[2] == 156
# Minimisation picks the smaller mean; no budget means no allocation.
src2 = "[b, t, s] = simopt2([9 11; 6 8], 'min', 1); x = s.budget;"
r2 = run_source(src2)
assert float(r2.env["b"][0, 0]) == 2
assert list(r2.env["t"][:, 4]) == [0, 0]
# A clearly worse, low-variance system gets little OCBA budget:
# means 10, 9.8, 0 with the third far behind.
src3 = ("[b, t, s] = simopt2([9 11 10 10; 8.8 10.8 9.8 9.8; "
        "-0.1 0.1 0 0], 'max', 0.5, 0.05, 90); x = s.pcs;")
r3 = run_source(src3)
assert float(r3.env["b"][0, 0]) == 1
assert sum(r3.env["t"][:, 4]) == 90                # budget fully spent
assert r3.env["t"][2, 4] < r3.env["t"][1, 4]       # doubt gets budget
expect_error("[b, t, s] = simopt2([9 11], 'max', 1);")
expect_error("[b, t, s] = simopt2([9; 6], 'max', 1);")
expect_error("[b, t, s] = simopt2([9 11; 6 8], 'up', 1);")
expect_error("[b, t, s] = simopt2([9 11; 6 8], 'max', -1);")
print("phase 460 simopt2: all tests passed")
