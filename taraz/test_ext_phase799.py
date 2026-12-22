#!/usr/bin/env python3
"""Phase 799 tests: taylorrule + phillipscurve. Hand values."""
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


def lit(v):
    return "[" + ";".join(f"{x:.12g}" for x in np.ravel(v)) + "]"


# Taylor original: i = 2 + pi + .5(pi-2) + .5 ygap
# pi=2,ygap=0 -> 4 ; pi=4,ygap=1 -> 2+4+1+0.5=7.5 ;
# pi=6,ygap=-1 -> 2+6+2-0.5=9.5
it = run_source("[i, st] = taylorrule([2; 4; 6], [0; 1; -1]);")
check("taylor hand rates",
      np.allclose(it.env["i"].ravel(), [4, 7.5, 9.5], atol=1e-12))
s = it.env["st"].data[0][0]
check("taylor stats", abs(s["mean"][0, 0] - 7) < 1e-12
      and s["min"][0, 0] == 4 and s["max"][0, 0] == 9.5
      and abs(s["realrate"][0, 0] - 3) < 1e-12)
# custom params: rstar=1, pistar=3, phi_pi=1, phi_y=0 -> i=1+pi+(pi-3)
it = run_source("[i, st] = taylorrule([3; 5], [9; 9], 1, 3, 1, 0);")
check("taylor custom params",
      np.allclose(it.env["i"].ravel(), [4, 8], atol=1e-12))
# Taylor principle: pi up 1 -> i up 1.5 with defaults
it = run_source("[i, st] = taylorrule([2; 3], [0; 0]);")
check("taylor principle slope 1.5",
      abs(np.diff(it.env["i"].ravel())[0] - 1.5) < 1e-12)

# Phillips exact line pi = 5 - 0.5 u -> kappa .5, nairu 10
u = np.arange(2.0, 12.0)
pi = 5 - 0.5 * u
it = run_source(f"[b, st] = phillipscurve({lit(pi)}, {lit(u)});")
s = it.env["st"].data[0][0]
check("phillips exact coefs",
      np.allclose(it.env["b"].ravel(), [5, -0.5], atol=1e-12))
check("phillips kappa/nairu", abs(s["kappa"][0, 0] - 0.5) < 1e-12
      and abs(s["nairu"][0, 0] - 10) < 1e-10)
check("phillips r2=1", abs(s["r2"][0, 0] - 1) < 1e-12)

# expectations-augmented: pi = 2 - 0.4 u + 0.8 pie exactly
rng = np.random.default_rng(3)
n = 80
u = 5 + rng.standard_normal(n)
pie = 2 + 0.5 * rng.standard_normal(n)
pi = 2 - 0.4 * u + 0.8 * pie + 0.01 * rng.standard_normal(n)
it = run_source(f"[b, st] = phillipscurve({lit(pi)}, {lit(u)}, "
                f"{lit(pie)});")
b = it.env["b"].ravel()
check("phillips expectations version recovers",
      np.allclose(b, [2, -0.4, 0.8], atol=0.05))
s = it.env["st"].data[0][0]
check("phillips se/p sane", np.all(s["se"] > 0) and s["p"][1, 0] < 1e-6)

err("taylor length mismatch", "[i, st] = taylorrule([2; 3], [0]);")
err("phillips constant unemployment",
    "[b, st] = phillipscurve(sin((1:20)'), 5*ones(20, 1));")

print(f"phase 799: {PASS} checks passed")
