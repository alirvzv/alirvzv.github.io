#!/usr/bin/env python3
"""Phase 351 tests: fitgmdist (EM Gaussian mixture)."""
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


# Two tight clusters at 0 and 10, equal size: means recovered,
# weights 1/2, posterior at a centre concentrated.
X = "[-0.3;-0.1;0.1;0.3;9.7;9.9;10.1;10.3]"
src = f"gm = fitgmdist({X}, 2, 'Seed', 0); "
mus = sorted(float(v) for v in val(src + "x = gm.Mu;", "x").ravel())
assert abs(mus[0]) < 0.05 and abs(mus[1] - 10) < 0.05, mus
w = val(src + "x = gm.ComponentProportion;", "x").ravel()
assert all(abs(float(v) - 0.5) < 0.02 for v in w)
post = val(src + "[pp, ll] = posteriorGMM(gm, [0;10]); x = pp;", "x")
assert all(abs(float(post[i].sum()) - 1.0) < 1e-9 for i in range(2))
assert float(post.max(axis=1).min()) > 0.99
idx = val(src + f"x = clusterGMM(gm, {X});", "x").ravel()
assert len(set(float(v) for v in idx[:4])) == 1
assert len(set(float(v) for v in idx[4:])) == 1
assert idx[0] != idx[4]
assert bool(val(src + "x = gm.Converged;", "x")[0, 0]) is True
# BIC prefers 2 components on bimodal data, 1 on unimodal-ish data
# is not asserted (EM variance), only the bimodal direction.
bic2 = num(src + "x = gm.BIC;")
bic1 = num(f"gm = fitgmdist({X}, 1); x = gm.BIC;")
assert bic2 < bic1
# pdf integrates roughly: density at a centre >> density midway.
assert num(src + "x = pdfGMM(gm, 0);") > \
    100 * num(src + "x = pdfGMM(gm, 5);")
# Diagonal covariance has zero off-diagonals.
srcd = ("gm = fitgmdist([0 0; 0.2 0.1; -0.1 0.2; 9 9; 9.2 8.9; "
        "8.9 9.1], 2, 'CovarianceType', 'diagonal'); "
        "S = gm.Sigma{1}; ")
assert abs(num(srcd + "x = S(1,2);")) < 1e-12
# Shared covariance: both Sigma cells equal.
srcs = ("gm = fitgmdist([0 0; 0.2 0.1; -0.1 0.2; 9 9; 9.2 8.9; "
        "8.9 9.1], 2, 'CovarianceType', 'shared'); "
        "S1 = gm.Sigma{1}; S2 = gm.Sigma{2}; ")
assert abs(num(srcs + "x = S1(1,1) - S2(1,1);")) < 1e-12
expect_error(f"gm = fitgmdist({X}, 9);")
expect_error(f"gm = fitgmdist({X}, 0);")
expect_error(f"gm = fitgmdist({X}, 2, 'CovarianceType', 'spherical');")
expect_error(src + "pp = posteriorGMM(gm, [1 2; 3 4]);")
print("phase 351 fitgmdist: all tests passed")
