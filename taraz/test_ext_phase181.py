#!/usr/bin/env python3
"""Phase 181 tests: lyap, dlyap, care, dare. Hand-computed values."""
import numpy as np

from mr import run_source, EvalError

PASS = 0


def check(name, cond):
    global PASS
    assert cond, f"FAILED: {name}"
    PASS += 1
    print(f"ok {PASS}: {name}")


def val(src, var):
    return run_source(src).env[var]


def err(name, src):
    try:
        run_source(src)
    except EvalError:
        check(name, True)
        return
    check(name, False)


# lyap diag: -2 x11 + 1 = 0 -> 1/2 ; -4 x22 + 1 = 0 -> 1/4
check("lyap diagonal", np.allclose(
    val("X = lyap([-1 0; 0 -2], eye(2));", "X"),
    [[0.5, 0], [0, 0.25]]))
# lyap residual on a coupled system
it = run_source("A = [-2 1; 0 -3]; Q = [2 0; 0 1]; X = lyap(A, Q);"
                "R = A*X + X*A' + Q;")
check("lyap residual", np.allclose(it.env["R"], 0, atol=1e-10))
# Sylvester diag: (1+3)x11 = -1, (2+4)x22 = -1
check("lyap Sylvester", np.allclose(
    val("X = lyap([1 0; 0 2], [3 0; 0 4], eye(2));", "X"),
    [[-0.25, 0], [0, -1 / 6]]))
# dlyap diag: x = 1/(1-a^2): 4/3 and 16/15
check("dlyap diagonal", np.allclose(
    val("X = dlyap([0.5 0; 0 0.25], eye(2));", "X"),
    [[4 / 3, 0], [0, 16 / 15]]))
it = run_source("A = [0.5 0.2; 0 0.3]; B = [0.4 0; 0.1 0.6];"
                "C = eye(2); X = dlyap(A, B, C); R = A*X*B' - X + C;")
check("dlyap generalized residual", np.allclose(it.env["R"], 0, atol=1e-10))
# scalar care: -X^2 + 1 = 0 -> X = 1, G = 1, L = -1
it = run_source("[X, L, G] = care(0, 1, 1, 1);")
check("care scalar", np.allclose(it.env["X"], [[1]])
      and np.allclose(it.env["G"], [[1]])
      and np.allclose(it.env["L"], [[-1]]))
# double integrator care: X = [[sqrt3,1],[1,sqrt3]], G = [1, sqrt3]
it = run_source("[X, L, G] = care([0 1; 0 0], [0; 1], eye(2), 1);")
check("care double integrator",
      np.allclose(it.env["X"], [[np.sqrt(3), 1], [1, np.sqrt(3)]])
      and np.allclose(it.env["G"], [[1, np.sqrt(3)]])
      and np.allclose(sorted(it.env["L"].ravel(), key=lambda z: z.imag),
                      [-np.sqrt(3) / 2 - 0.5j, -np.sqrt(3) / 2 + 0.5j]))
# scalar dare: X^2 = X + 1 -> X = (1+sqrt5)/2, G = X/(1+X), L = 1-G
phi = (1 + np.sqrt(5)) / 2
it = run_source("[X, L, G] = dare(1, 1, 1, 1);")
check("dare scalar", np.allclose(it.env["X"], [[phi]])
      and np.allclose(it.env["G"], [[phi / (1 + phi)]])
      and np.allclose(it.env["L"], [[1 - phi / (1 + phi)]]))
# dare residual on the double integrator
it = run_source("A = [1 1; 0 1]; B = [0; 1]; [X, L, G] = dare(A, B, eye(2), 1);"
                "R = A'*X*A - X - (A'*X*B)*inv(1 + B'*X*B)*(B'*X*A) + eye(2);")
check("dare residual", np.allclose(it.env["R"], 0, atol=1e-9)
      and np.all(np.abs(it.env["L"]) < 1))
# default R = I
check("care default R", np.allclose(
    val("X = care(0, 1, 4);", "X"), [[2]]))

err("lyap size mismatch", "X = lyap(eye(2), eye(3));")
err("lyap non-square A", "X = lyap([1 2 3; 4 5 6], eye(2));")
err("care non-symmetric Q", "X = care([0 1; 0 0], [0; 1], [1 2; 0 1], 1);")
err("care indefinite R", "X = care(0, 1, 1, -1);")
err("dare wrong B rows", "X = dare(eye(2), [1; 1; 1], eye(2), 1);")

print(f"phase 181: {PASS} checks passed")
