#!/usr/bin/env python3
"""Phase 183 tests: canoncorr. Hand-computed values."""
import numpy as np

from mr import run_source, EvalError

PASS = 0


def check(name, cond):
    global PASS
    assert cond, f"FAILED: {name}"
    PASS += 1
    print(f"ok {PASS}: {name}")


def err(name, src):
    try:
        run_source(src)
    except EvalError:
        check(name, True)
        return
    check(name, False)


# single variable each: r = |corr(x,y)| = 6.5/sqrt(5*8.75)
it = run_source("x = [1; 2; 3; 4; 5; 6]; y = [1; 2; 3; 5; 6; 7];"
                "[A, B, r, U, V, st] = canoncorr(x, y);")
dx = np.arange(1, 7) - 3.5
dy = np.array([1, 2, 3, 5, 6, 7.]) - 4
r_hand = abs(dx @ dy) / np.sqrt((dx @ dx) * (dy @ dy))
check("canoncorr 1x1 r = |corr|", np.allclose(it.env["r"], [[r_hand]]))
check("canoncorr scores unit variance",
      np.allclose(np.var(it.env["U"], axis=0, ddof=1), [1])
      and np.allclose(np.var(it.env["V"], axis=0, ddof=1), [1]))
check("canoncorr A = 1/sd(x)",
      np.allclose(abs(it.env["A"][0, 0]), 1 / np.std(dx, ddof=1)))
st = it.env["st"].data[0][0]
check("bartlett wilks = 1-r^2, df = 1",
      np.allclose(st["wilks"], [[1 - r_hand ** 2]])
      and np.allclose(st["df"], [[1]])
      and 0 <= st["p"][0, 0] <= 1)

# orthogonal construction: a,b,c mutually orthogonal, mean zero (n=8)
# X = [a b], Y = [0.6a+0.8c, b]  ->  canonical r = [1, 0.6]
src = ("a = [1; 1; -1; -1; 1; 1; -1; -1];"
       "b = [1; -1; 1; -1; 1; -1; 1; -1];"
       "c = [1; -1; -1; 1; 1; -1; -1; 1];"
       "X = [a b]; Y = [0.6*a + 0.8*c, b];"
       "[A, B, r, U, V, st] = canoncorr(X, Y);")
it = run_source(src)
check("canoncorr constructed r = [1 0.6]",
      np.allclose(it.env["r"], [[1.0, 0.6]], atol=1e-10))
# corr(U_j, V_j) = r_j and cross-correlations vanish
U, V = it.env["U"], it.env["V"]
C = np.corrcoef(np.hstack([U, V]).T)
check("canoncorr score correlations",
      np.allclose([C[0, 2], C[1, 3]], [1.0, 0.6], atol=1e-10)
      and abs(C[0, 3]) < 1e-10 and abs(C[1, 2]) < 1e-10
      and abs(C[0, 1]) < 1e-10 and abs(C[2, 3]) < 1e-10)
st = it.env["st"].data[0][0]
# second Bartlett row: wilks = 1-0.36 = 0.64, df = (2-1)(2-1) = 1
# chisq = -(8-1-2.5)*ln(0.64) = -4.5*ln(0.64)
check("bartlett second row",
      np.allclose(st["wilks"][1, 0], 0.64)
      and np.allclose(st["df"][1, 0], 1)
      and np.allclose(st["chisq"][1, 0], -4.5 * np.log(0.64)))
check("bartlett df sequence", np.allclose(st["df"].ravel(), [4, 1]))

err("canoncorr row mismatch",
     "[A, B, r] = canoncorr(rand(10, 2), rand(9, 2));")
err("canoncorr too few rows",
     "[A, B, r] = canoncorr([1 2; 3 4; 5 6; 7 9], [1 0; 0 1; 1 1; 2 1]);")
err("canoncorr constant column",
     "X = [ones(10, 1), (1:10)']; [A, B, r] = canoncorr(X, [(1:10)', (10:-1:1)']);")
err("canoncorr collinear columns",
     "x = (1:12)'; [A, B, r] = canoncorr([x, 2*x], [x, x.^2]);")

print(f"phase 183: {PASS} checks passed")
