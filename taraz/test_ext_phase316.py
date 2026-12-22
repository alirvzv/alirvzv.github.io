#!/usr/bin/env python3
"""Phase 316 tests: deasbm. Hand-computed expected values."""
from mr import run_source, EvalError


def val(src, var):
    return run_source(src).env[var]


def expect_error(src):
    try:
        run_source(src)
    except EvalError:
        return
    raise AssertionError(f"expected EvalError: {src}")

# DMU1=(1,1)->1 efficient. DMU2=(1,2)->1: slack (0,1), rho =
# 1 - (0 + 1/2)/2 = 0.75 (CCR radial score would be 1: weakly eff.).
# DMU3=(2,2)->1: slack (1,1), rho = 1 - (1/2+1/2)/2 = 0.5.
src = "[rho, lam, si, so, info] = deasbm([1 1; 1 2; 2 2], [1; 1; 1]); "
rho = val(src + "x = rho;", "x").ravel()
assert abs(rho[0] - 1) < 1e-9 and abs(rho[1] - 0.75) < 1e-9
assert abs(rho[2] - 0.5) < 1e-9
si = val(src + "x = si;", "x")
assert abs(si[1, 0]) < 1e-9 and abs(si[1, 1] - 1) < 1e-9
assert abs(si[2, 0] - 1) < 1e-9 and abs(si[2, 1] - 1) < 1e-9
lam = val(src + "x = lam;", "x")
assert abs(lam[1, 0] - 1) < 1e-9 and abs(lam[2, 0] - 1) < 1e-9
assert float(val(src + "x = info.nEfficient;", "x")[0, 0]) == 1
ti = val(src + "x = info.targetIn;", "x")
assert abs(ti[1, 0] - 1) < 1e-9 and abs(ti[1, 1] - 1) < 1e-9
# Output shortfall: DMU2=(1)->0.5 vs DMU1=(1)->1: s+ = 0.5,
# rho = 1 / (1 + 0.5/0.5) = 0.5.
rho2 = val("rho = deasbm([1; 1], [1; 0.5]); x = rho;", "x").ravel()
assert abs(rho2[0] - 1) < 1e-9 and abs(rho2[1] - 0.5) < 1e-9
# VRS: small unit (0.5)->0.4 is on the VRS frontier (convex hull)
# but CRS-dominated by (1)->1 scaled by 0.5 giving 0.5 > 0.4:
# CRS slack s+ = 0.1, rho = 1/(1+0.1/0.4) = 0.8.
crs = val("rho = deasbm([1; 0.5], [1; 0.4]); x = rho;", "x").ravel()
vrs = val("rho = deasbm([1; 0.5], [1; 0.4], 'vrs'); x = rho;",
          "x").ravel()
assert abs(crs[1] - 0.8) < 1e-9
assert abs(vrs[1] - 1) < 1e-9 and vrs[1] >= crs[1]
# Units invariance: rescaling a column leaves rho unchanged.
r3 = val("rho = deasbm([10 1; 10 2; 20 2], [7; 7; 7]); x = rho;",
         "x").ravel()
assert max(abs(r3 - rho)) < 1e-9
expect_error("rho = deasbm([1 0; 1 2], [1; 1]);")
expect_error("rho = deasbm([1; 2], [1; 1], 'irs');")
expect_error("rho = deasbm([1; 2], [1; 1; 1]);")
print("phase 316 deasbm: all tests passed")
