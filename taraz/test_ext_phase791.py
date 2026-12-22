#!/usr/bin/env python3
"""Phase 791 tests: tobithet (heteroskedastic Tobit)."""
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


# no censoring + empty Z -> OLS exactly (homoskedastic collapse)
x = np.arange(10.0)
y = 1 + 2 * x + np.array([.2, -.1, -.2, -.1, .2] * 2)
it = run_source(f"[b, st] = tobithet({lit(x)}, {lit(y)}, [], -inf);")
check("tobithet uncensored = OLS",
      np.allclose(it.env["b"].ravel(), [1, 2], atol=1e-7))

# heteroskedastic simulation: log sigma = 0.6 z, censor at 0
rng = np.random.default_rng(17)
n = 3000
x = rng.uniform(0, 2, n)
z = rng.standard_normal(n)
sigma = np.exp(0.6 * z)
ystar = -1 + 1.5 * x + sigma * rng.standard_normal(n)
y = np.maximum(ystar, 0)
it = run_source(f"[b, st] = tobithet({lit(x)}, {lit(y)}, {lit(z)});")
b = it.env["b"].ravel()
s = it.env["st"].data[0][0]
gam = s["gamma"].ravel()
check("tobithet recovers slopes",
      abs(b[0] + 1) < 0.2 and abs(b[1] - 1.5) < 0.15)
check("tobithet recovers variance eq",
      abs(gam[0]) < 0.15 and abs(gam[1] - 0.6) < 0.12)
check("tobithet censoring count",
      s["nleft"][0, 0] == int(np.sum(y == 0)))
check("tobithet sigma varies with z",
      np.corrcoef(s["sigma"].ravel(), sigma)[0, 1] > 0.95)
# likelihood beats the homoskedastic tobit of phase 188
it2 = run_source(f"[b2, st2] = tobit({lit(x)}, {lit(y)});")
ll_hom = it2.env["st2"].data[0][0]["loglik"][0, 0]
check("tobithet loglik beats homoskedastic",
      s["loglik"][0, 0] > ll_hom + 20)

err("tobithet y below lower",
    "[b, st] = tobithet((1:20)', [-1; (2:20)'], sin((1:20)'));")
err("tobithet Z length mismatch",
    "[b, st] = tobithet((1:20)', (1:20)', (1:10)');")

print(f"phase 791: {PASS} checks passed")
