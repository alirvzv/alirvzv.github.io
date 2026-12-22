#!/usr/bin/env python3
"""Phase 792 tests: heckman two-step selection correction."""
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


def litm(M):
    return "[" + ";".join(" ".join(f"{v:.12g}" for v in row)
                           for row in np.atleast_2d(M)) + "]"


# y = 1 + 2x + e, selection on z (excluded) with corr(u,e)=0.8
rng = np.random.default_rng(13)
n = 4000
x = rng.standard_normal(n)
z = rng.standard_normal(n)
u = rng.standard_normal(n)
e = 0.8 * u + 0.6 * rng.standard_normal(n)
s = (0.2 + 0.5 * x + 1.0 * z + u > 0).astype(float)
y = 1 + 2 * x + e
y_obs = np.where(s == 1, y, 0.0)
it = run_source(f"[b, st] = heckman({lit(x)}, {lit(y_obs)}, "
                f"{litm(np.column_stack([x, z]))}, {lit(s)});")
b = it.env["b"].ravel()
st = it.env["st"].data[0][0]
# OLS on the selected sample is biased (selection loads on x and u)
sel = s == 1
bols = np.polyfit(x[sel], y[sel], 1)
check("heckman recovers slope", abs(b[1] - 2) < 0.15)
check("heckman recovers intercept", abs(b[0] - 1) < 0.2)
check("heckman closer than selected OLS",
      abs(b[0] - 1) < abs(bols[1] - 1))
check("heckman rho positive near 0.8",
      0.4 < st["rho"][0, 0] < 1.0)
check("heckman sigma near 1", abs(st["sigma"][0, 0] - 1) < 0.25)
check("heckman gamma z coef near 1",
      abs(st["gamma"][2, 0] - 1) < 0.15)
check("heckman nsel", st["nsel"][0, 0] == int(sel.sum()))

# no selection bias (rho=0): imr coefficient near 0
rng = np.random.default_rng(30)
u = rng.standard_normal(n)
s = (z + u > 0).astype(float)
y = 1 + 2 * x + rng.standard_normal(n)
it = run_source(f"[b, st] = heckman({lit(x)}, "
                f"{lit(np.where(s == 1, y, 0))}, "
                f"{litm(np.column_stack([x, z]))}, {lit(s)});")
st = it.env["st"].data[0][0]
check("heckman imr ~ 0 when rho=0", abs(st["imr"][0, 0]) < 0.15)
check("heckman slope still recovered",
      abs(it.env["b"][1, 0] - 2) < 0.15)

err("heckman s not binary",
    "[b, st] = heckman(sin((1:40)'), (1:40)', cos((1:40)'), (1:40)');")
err("heckman all selected",
    "[b, st] = heckman(sin((1:40)'), (1:40)', cos((1:40)'), "
    "ones(40, 1));")

print(f"phase 792: {PASS} checks passed")
