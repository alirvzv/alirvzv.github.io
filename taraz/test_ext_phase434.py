#!/usr/bin/env python3
"""Phase 434 tests: lmi. Hand-computed optima."""
import numpy as np

from mr import run_source, EvalError


def val(src, var):
    return run_source(src).env[var]


def num(src, var="x"):
    return float(np.asarray(val(src, var), dtype=float)[0, 0])


def expect_error(src):
    try:
        run_source(src)
    except EvalError:
        return
    raise AssertionError(f"expected EvalError: {src}")


# F(x) = diag(-1+x, -1-x): lambda_max minimized at x=0, t=-1.
src = "[x, t, info] = lmi([-1 0; 0 -1], [1 0; 0 -1]); "
assert abs(num(src + "y = x;", "y") - 0.0) < 1e-6
assert abs(num(src + "y = t;", "y") + 1.0) < 1e-6
assert bool(np.asarray(val(src + "y = info.feasible;", "y"))[0, 0])

# F(x) = [x 1; 1 -x]: eigenvalues +-sqrt(x^2+1), min t = 1 at x = 0
# (infeasible LMI, t must stay positive).
src = "[x, t, info] = lmi([0 1; 1 0], [1 0; 0 -1]); "
assert abs(num(src + "y = t;", "y") - 1.0) < 1e-6
assert abs(num(src + "y = x;", "y")) < 1e-4
assert not bool(np.asarray(val(src + "y = info.feasible;", "y"))[0, 0])

# Lyapunov LMI for A = [0 1; -2 -3]: find P = [p q; q r] > 0 with
# A'P + PA < 0.  Parametrize x = [p, q, r]; F = -(A'P+PA) blocks and
# -P stacked as block diagonal via 4x4 matrices built by hand here.
A = np.array([[0.0, 1.0], [-2.0, -3.0]])
basis = [np.array([[1.0, 0.0], [0.0, 0.0]]),
         np.array([[0.0, 1.0], [1.0, 0.0]]),
         np.array([[0.0, 0.0], [0.0, 1.0]])]
# F(x) = blkdiag(A'P+PA + 0.1 I, -P) + ... use F0 = blkdiag(0.1I, 0)
def blk(M, N):
    out = np.zeros((4, 4))
    out[:2, :2], out[2:, 2:] = M, N
    return out
F0 = blk(0.1 * np.eye(2), np.zeros((2, 2)))
Fs = [blk(A.T @ E + E @ A, -E) for E in basis]
def fmt(M):
    return "[" + "; ".join(" ".join(f"{v:.17g}" for v in row)
                           for row in M) + "]"
src = ("[x, t, info] = lmi(" + fmt(F0) + ", " +
       ", ".join(fmt(F) for F in Fs) + "); ")
xv = np.asarray(val(src + "y = x;", "y"), dtype=float).ravel()
t = num(src + "y = t;", "y")
P = xv[0] * basis[0] + xv[1] * basis[1] + xv[2] * basis[2]
assert t < 0
assert np.min(np.linalg.eigvalsh(P)) > 0
assert np.max(np.linalg.eigvalsh(A.T @ P + P @ A + 0.1 * np.eye(2))) < 0
# Reported F matches F(x) rebuilt independently.
Fgot = np.asarray(val(src + "y = info.F;", "y"), dtype=float)
Fwant = F0 + sum(xv[j] * Fs[j] for j in range(3))
assert np.max(np.abs(Fgot - Fwant)) < 1e-9
assert abs(np.max(np.linalg.eigvalsh(Fgot)) - t) < 1e-9

expect_error("[x,t] = lmi([0 1; 0 0], eye(2));")       # not symmetric
expect_error("[x,t] = lmi(eye(2), eye(3));")            # size mismatch
expect_error("[x,t] = lmi(eye(2));")                     # too few inputs
print("phase 434 lmi: all tests passed")
