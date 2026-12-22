#!/usr/bin/env python3
"""Phase 182 tests: place, acker, lqr. Hand-computed values."""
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


# double integrator, poles -1,-2: s^2+3s+2 -> K = [2 3]
check("place double integrator", np.allclose(
    val("K = place([0 1; 0 0], [0; 1], [-1 -2]);", "K"), [[2, 3]]))
check("acker double integrator", np.allclose(
    val("K = acker([0 1; 0 0], [0; 1], [-1 -2]);", "K"), [[2, 3]]))
# complex conjugate poles -1+-2i: s^2+2s+5 -> K = [5 2]
check("acker complex poles", np.allclose(
    val("K = acker([0 1; 0 0], [0; 1], [-1+2i -1-2i]);", "K"),
    [[5, 2]]))
# third-order companion, poles -1,-2,-3: s^3+6s^2+11s+6
check("acker third order", np.allclose(
    val("A = [0 1 0; 0 0 1; 0 0 0]; K = acker(A, [0; 0; 1], [-1 -2 -3]);",
        "K"), [[6, 11, 6]]))
# multi-input place: closed-loop eigenvalues are the requested poles
it = run_source("A = [0 1 0; 0 0 1; -1 -2 -3]; B = [0 0; 1 0; 0 1];"
                "K = place(A, B, [-1 -2 -4]); e = eig(A - B*K);")
check("place multi-input eigenvalues",
      np.allclose(sorted(it.env["e"].ravel().real), [-4, -2, -1], atol=1e-8)
      and it.env["K"].shape == (2, 3))
# lqr double integrator = care solution: K = [1 sqrt3], S = [[sqrt3,1],[1,sqrt3]]
it = run_source("[K, S, e] = lqr([0 1; 0 0], [0; 1], eye(2), 1);")
check("lqr double integrator",
      np.allclose(it.env["K"], [[1, np.sqrt(3)]])
      and np.allclose(it.env["S"], [[np.sqrt(3), 1], [1, np.sqrt(3)]])
      and np.all(it.env["e"].real < 0))
# scalar lqr: A=0,B=1,Q=4,R=1 -> S=2, K=2, e=-2
it = run_source("[K, S, e] = lqr(0, 1, 4, 1);")
check("lqr scalar", np.allclose(it.env["K"], [[2]])
      and np.allclose(it.env["S"], [[2]])
      and np.allclose(it.env["e"], [[-2]]))
# heavier control penalty -> smaller gain (R=4: S=1, K=1/4)
it = run_source("[K, S, e] = lqr(0, 1, 1, 4);")
check("lqr R scaling", np.allclose(it.env["S"], [[2]])
      and np.allclose(it.env["K"], [[0.5]]))

err("place wrong pole count", "K = place([0 1; 0 0], [0; 1], [-1]);")
err("place non-conjugate poles",
    "K = place([0 1; 0 0], [0; 1], [-1+2i -2]);")
err("place uncontrollable", "K = place([-1 0; 0 -2], [1; 0], [-3 -4]);")
err("acker multi-input", "K = acker([0 1; 0 0], eye(2), [-1 -2]);")
err("lqr indefinite Q", "[K, S, e] = lqr(0, 1, -1, 1);")
err("lqr singular R", "[K, S, e] = lqr([0 1; 0 0], [0; 1], eye(2), 0);")

print(f"phase 182: {PASS} checks passed")
