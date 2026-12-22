#!/usr/bin/env python3
"""Phase 796 tests: rbc. Hand steady state + equation residuals."""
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


alpha, beta, delta, rho, sigma, T = 0.33, 0.99, 0.025, 0.95, 0.01, 60
it = run_source(f"[irf, st] = rbc({alpha}, {beta}, {delta}, {rho}, "
                f"{sigma}, {T});")
irf = it.env["irf"]
s = it.env["st"].data[0][0]
check("rbc irf shape", irf.shape == (T, 6))

# hand steady state
R = 1 / beta
mpk = R - 1 + delta
K = (alpha / mpk) ** (1 / (1 - alpha))
Y = K ** alpha
check("rbc steady K/Y/C/I/R",
      abs(s["K"][0, 0] - K) < 1e-12 and abs(s["Y"][0, 0] - Y) < 1e-12
      and abs(s["I"][0, 0] - delta * K) < 1e-12
      and abs(s["C"][0, 0] - (Y - delta * K)) < 1e-12
      and abs(s["R"][0, 0] - R) < 1e-12)
check("rbc shares sum to 1",
      abs(s["sharec"][0, 0] + s["sharei"][0, 0] - 1) < 1e-12)

a, y, c, i, k, r = (irf[:, j] for j in range(6))
check("rbc technology decays rho^t sigma",
      np.allclose(a, sigma * rho ** np.arange(T), atol=1e-14))
check("rbc k predetermined, y jumps by sigma",
      k[0] == 0 and abs(y[0] - sigma) < 1e-14)
check("rbc c and i jump up, i more than c",
      c[0] > 0 and i[0] > c[0])
check("rbc production y = a + alpha k",
      np.allclose(y, a + alpha * k, atol=1e-14))
check("rbc resource y = sc c + si i",
      np.allclose(y, s["sharec"][0, 0] * c + s["sharei"][0, 0] * i,
                  atol=1e-12))
# capital accumulation into next period
check("rbc accumulation",
      np.allclose(k[1:], (1 - delta) * k[:-1] + delta * i[:-1],
                  atol=1e-12))
# Euler: c' - c = beta*mpk * r'  (deterministic path = expectation)
check("rbc Euler equation",
      np.allclose(c[1:] - c[:-1], beta * mpk * r[1:], atol=1e-10))
check("rbc stable: irf dies out", np.max(np.abs(irf[-1])) < 5e-3
      and np.max(np.abs(irf[-1])) < np.max(np.abs(irf[0]))
      and abs(s["phik"][0, 0]) < 1)
check("rbc k humps then falls", k[5] > k[1] > 0 and k[-1] < k[20])

# defaults run
it = run_source("[irf, st] = rbc();")
check("rbc defaults", it.env["irf"].shape == (40, 6))

err("rbc alpha out of range", "[irf, st] = rbc(1.2);")
err("rbc beta out of range", "[irf, st] = rbc(0.33, 1);")
err("rbc rho unit root", "[irf, st] = rbc(0.33, 0.99, 0.025, 1);")

print(f"phase 796: {PASS} checks passed")
