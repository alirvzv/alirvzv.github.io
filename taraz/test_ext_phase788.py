#!/usr/bin/env python3
"""Phase 788 tests: iv2sls. Manual formula + endogenous simulation."""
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


# just-identified vs the textbook formula b = (Z'D)^-1 Z'y
rng = np.random.default_rng(4)
n = 60
z = rng.standard_normal(n)
x = 0.8 * z + rng.standard_normal(n)
y = 1 + 2 * x + rng.standard_normal(n)
it = run_source(f"[b, st] = iv2sls({lit(y)}, {lit(x)}, {lit(z)});")
D = np.column_stack([np.ones(n), x])
W = np.column_stack([np.ones(n), z])
b_ref = np.linalg.solve(W.T @ D, W.T @ y)
check("iv2sls just-identified formula",
      np.allclose(it.env["b"].ravel(), b_ref, atol=1e-9))
s = it.env["st"].data[0][0]
check("iv2sls sargan nan when just identified",
      np.isnan(s["sargan"][0, 0]))

# endogenous x: OLS biased up, 2SLS recovers; two valid instruments
rng = np.random.default_rng(19)
n = 4000
z1, z2 = rng.standard_normal(n), rng.standard_normal(n)
u = rng.standard_normal(n)
x = z1 + 0.7 * z2 + u + 0.3 * rng.standard_normal(n)
y = 1 + 2 * x + 1.5 * u + rng.standard_normal(n)
bols = np.polyfit(x, y, 1)[0]
it = run_source(f"[b, st] = iv2sls({lit(y)}, {lit(x)}, "
                f"{litm(np.column_stack([z1, z2]))});")
b = it.env["b"].ravel()
s = it.env["st"].data[0][0]
check("iv2sls recovers 2", abs(b[1] - 2) < 0.1 and abs(b[0] - 1) < 0.15)
check("iv2sls beats OLS bias", bols > 2.25 and b[1] < bols - 0.15)
check("iv2sls first-stage F huge", s["firststageF"][0, 0] > 100)
check("iv2sls sargan accepts valid instruments",
      s["sarganp"][0, 0] > 0.01)
check("iv2sls se/p sane", np.all(s["se"] > 0) and s["p"][1, 0] < 1e-10)

# invalid instrument (correlated with error) -> Sargan rejects
z3 = u + 0.2 * rng.standard_normal(n)
it = run_source(f"[b, st] = iv2sls({lit(y)}, {lit(x)}, "
                f"{litm(np.column_stack([z1, z3]))});")
s = it.env["st"].data[0][0]
check("iv2sls sargan rejects invalid instrument",
      s["sarganp"][0, 0] < 0.001)

err("iv2sls too few instruments",
    "[b, st] = iv2sls(sin((1:40)'), [sin((1:40)') cos((1:40)')], "
    "sin((1:40)'));")
err("iv2sls length mismatch",
    "[b, st] = iv2sls((1:40)', (1:30)', (1:40)');")

print(f"phase 788: {PASS} checks passed")
