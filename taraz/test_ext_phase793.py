#!/usr/bin/env python3
"""Phase 793 tests: did. Hand cell means + covariate case."""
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


# hand cells: control 10 -> 12 (+2), treated 20 -> 27 (+7), att = 5
y = np.array([9, 11, 11, 13, 19, 21, 26, 28], float)
tr = np.array([0, 0, 0, 0, 1, 1, 1, 1], float)
po = np.array([0, 0, 1, 1, 0, 0, 1, 1], float)
it = run_source(f"[att, st] = did({lit(y)}, {lit(tr)}, {lit(po)});")
s = it.env["st"].data[0][0]
check("did att hand value 5", abs(it.env["att"][0, 0] - 5) < 1e-12)
check("did means hand values",
      np.allclose(s["means"], [[10, 12], [20, 27]]))
check("did raw = att without covariates",
      abs(s["raw"][0, 0] - 5) < 1e-12)
check("did b = [10 10 2 5]",
      np.allclose(s["b"].ravel(), [10, 10, 2, 5], atol=1e-12))

# simulation with covariate: true att 3, covariate unbalanced
rng = np.random.default_rng(6)
n = 2000
tr = (rng.uniform(size=n) < 0.5).astype(float)
po = (rng.uniform(size=n) < 0.5).astype(float)
x = tr + rng.standard_normal(n)
y = 1 + 2 * tr + 1 * po + 3 * tr * po + 2 * x \
    + rng.standard_normal(n)
it = run_source(f"[att, st] = did({lit(y)}, {lit(tr)}, {lit(po)}, "
                f"{lit(x)});")
s = it.env["st"].data[0][0]
check("did covariate att recovers 3",
      abs(it.env["att"][0, 0] - 3) < 0.2)
check("did se/p sane", s["se"][0, 0] > 0 and s["p"][0, 0] < 1e-10)
# raw difference is contaminated by the covariate imbalance over time
# only through sampling; just check it is finite and near
check("did raw finite", np.isfinite(s["raw"][0, 0]))

err("did empty cell",
    "[att, st] = did((1:8)', [0;0;0;0;1;1;1;1], "
    "[0;0;1;1;0;0;0;0]);")
err("did treat not binary",
    "[att, st] = did((1:8)', (1:8)', [0;0;1;1;0;0;1;1]);")

print(f"phase 793: {PASS} checks passed")
