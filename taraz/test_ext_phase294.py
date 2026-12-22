#!/usr/bin/env python3
"""Phase 294 tests: distancecorr and partialcorr.

Known values: dcor(x,x)=1; dcor detects y=x^2 where Pearson is ~0;
independent seeded samples give small dcor and large permutation p;
partial correlation against the closed form from pairwise Pearson
correlations, and matrix form against the precision-matrix formula.
"""
import numpy as np

from mr import run_source, EvalError


def val(src, var="x"):
    return np.asarray(run_source(src).env[var], dtype=float)


def num(src, var="x"):
    return float(val(src, var)[0, 0])


def lit(X):
    X = np.atleast_2d(np.asarray(X, dtype=float))
    if X.shape[0] == 1 and X.size > 1:
        X = X.T
    return "[" + "; ".join(" ".join(repr(float(v)) for v in row)
                            for row in X) + "]"


def expect_error(src):
    try:
        run_source(src)
    except EvalError:
        return
    raise AssertionError(f"expected EvalError: {src}")


rng = np.random.default_rng(4)
x = rng.normal(size=200)
src = f"[dcor, dcov, stats] = distancecorr({lit(x)}, {lit(x)}); "
assert abs(num(src + "x = dcor;") - 1.0) < 1e-10
assert num(src + "x = stats.p;") <= 0.01

# y = x^2: Pearson ~ 0, distance correlation large.
y = x ** 2
assert abs(np.corrcoef(x, y)[0, 1]) < 0.15
src2 = (f"[dcor, dcov, stats] = distancecorr({lit(x)}, {lit(y)}, "
        "'Permutations', 199, 'Seed', 2); ")
assert num(src2 + "x = dcor;") > 0.35
assert num(src2 + "x = stats.p;") <= 0.01

# Independent samples: small dcor, non-significant p.
z = rng.normal(size=200)
src3 = (f"[dcor, dcov, stats] = distancecorr({lit(x)}, {lit(z)}, "
        "'Permutations', 199, 'Seed', 2); ")
assert num(src3 + "x = dcor;") < 0.2
assert num(src3 + "x = stats.p;") > 0.05
# dcov <= sqrt(dvarX*dvarY), dcor in [0,1].
assert 0 <= num(src3 + "x = dcor;") <= 1

# Multivariate: Y is a linear map of X -> strong dependence.
X2 = rng.normal(size=(150, 2))
Y2 = X2 @ np.array([[1.0, 2.0], [0.0, 1.0]])
src4 = (f"[dcor, dcov, stats] = distancecorr({lit(X2)}, {lit(Y2)}, "
        "'Permutations', 0); ")
assert num(src4 + "x = dcor;") > 0.5
assert np.isnan(num(src4 + "x = stats.p;"))

# Partial correlation closed form with one conditioning variable:
# r_xy.z = (r_xy - r_xz r_yz)/sqrt((1-r_xz^2)(1-r_yz^2)).
n = 500
zc = rng.normal(size=n)
xc = 0.8 * zc + rng.normal(size=n)
yc = 0.8 * zc + rng.normal(size=n)   # x,y independent given z
src5 = (f"[r, p, stats] = partialcorr({lit(xc)}, {lit(yc)}, "
        f"{lit(zc)}); ")
r_xy = np.corrcoef(xc, yc)[0, 1]
r_xz = np.corrcoef(xc, zc)[0, 1]
r_yz = np.corrcoef(yc, zc)[0, 1]
r_closed = (r_xy - r_xz * r_yz) / np.sqrt((1 - r_xz**2)
                                          * (1 - r_yz**2))
assert r_xy > 0.3                      # marginal correlation real
assert abs(num(src5 + "x = r;") - r_closed) < 1e-10
assert abs(num(src5 + "x = r;")) < 0.12
assert num(src5 + "x = p;") > 0.01
assert num(src5 + "x = stats.dof;") == n - 3

# Matrix form vs precision formula computed here.
X3 = np.c_[xc, yc, zc]
src6 = f"R = partialcorr({lit(X3)}); x = R;"
R = val(src6)
P = np.linalg.inv(np.cov(X3.T))
d = np.sqrt(np.diag(P))
R_ref = -P / np.outer(d, d)
np.fill_diagonal(R_ref, 1.0)
assert np.allclose(R, R_ref, atol=1e-10)
assert abs(R[0, 1] - r_closed) < 1e-10

expect_error("[d, c] = distancecorr([1; 2], [1; 2]);")       # n < 4
expect_error("[d, c] = distancecorr(ones(10, 1), "
             "[1;2;3;4;5;6;7;8;9;10]);")                    # constant
expect_error("[r, p] = partialcorr([1;2;3], [1;2;3], [1;2;3]);")
print("phase 294 distancecorr/partialcorr: all tests passed")
