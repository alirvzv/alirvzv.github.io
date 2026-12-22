#!/usr/bin/env python3
"""Phase 789 tests: gmm. Just-identified = IV; J test behaviour."""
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


# just identified: GMM == IV == (Z'D)^-1 Z'y exactly
rng = np.random.default_rng(4)
n = 60
z = rng.standard_normal(n)
x = 0.8 * z + rng.standard_normal(n)
y = 1 + 2 * x + rng.standard_normal(n)
it = run_source(f"[b, st] = gmm({lit(y)}, {lit(x)}, {lit(z)});")
D = np.column_stack([np.ones(n), x])
W = np.column_stack([np.ones(n), z])
b_ref = np.linalg.solve(W.T @ D, W.T @ y)
check("gmm just-identified = IV",
      np.allclose(it.env["b"].ravel(), b_ref, atol=1e-9))
s = it.env["st"].data[0][0]
check("gmm J nan just identified", np.isnan(s["J"][0, 0])
      and s["Jdf"][0, 0] == 0)

# overidentified, heteroskedastic errors: recovery + J accepts
rng = np.random.default_rng(31)
n = 4000
z1, z2, z3 = (rng.standard_normal(n) for _ in range(3))
u = rng.standard_normal(n)
x = z1 + 0.6 * z2 + 0.4 * z3 + u
eps = (0.5 + np.abs(z1)) * (u + 0.5 * rng.standard_normal(n))
y = 1 + 2 * x + eps
it = run_source(f"[b, st] = gmm({lit(y)}, {lit(x)}, "
                f"{litm(np.column_stack([z1, z2, z3]))});")
b = it.env["b"].ravel()
s = it.env["st"].data[0][0]
check("gmm recovers slope", abs(b[1] - 2) < 0.12)
check("gmm J accepts valid moments", s["Jp"][0, 0] > 0.01
      and s["Jdf"][0, 0] == 2 and s["J"][0, 0] >= 0)
check("gmm robust se positive", np.all(s["se"] > 0))

# invalid moment (instrument in the error) -> J rejects
zbad = eps + 0.1 * rng.standard_normal(n)
it = run_source(f"[b, st] = gmm({lit(y)}, {lit(x)}, "
                f"{litm(np.column_stack([z1, zbad]))});")
s = it.env["st"].data[0][0]
check("gmm J rejects invalid moment", s["Jp"][0, 0] < 0.001)

err("gmm too few moments",
    "[b, st] = gmm(sin((1:40)'), [sin((1:40)') cos((1:40)')], "
    "sin((1:40)'));")
err("gmm length mismatch", "[b, st] = gmm((1:40)', (1:30)', (1:40)');")

print(f"phase 789: {PASS} checks passed")
