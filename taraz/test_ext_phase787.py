#!/usr/bin/env python3
"""Phase 787 tests: panel FE/RE/Hausman."""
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


def run_panel(idv, tm, y, X):
    xl = "[" + ";".join(" ".join(f"{v:.12g}" for v in row)
                         for row in np.atleast_2d(X)) + "]"
    return run_source(f"[b, st] = panel({lit(idv)}, {lit(tm)}, "
                      f"{lit(y)}, {xl});")


# exact: y = alpha_i + 2 x, no noise -> FE = 2 exactly
rng = np.random.default_rng(5)
N, T = 8, 6
idv = np.repeat(np.arange(1, N + 1), T)
tm = np.tile(np.arange(1, T + 1), N)
alpha = rng.standard_normal(N) * 3
x = rng.standard_normal(N * T)
y = alpha[idv - 1] + 2 * x
it = run_panel(idv, tm, y, x.reshape(-1, 1))
check("panel FE exact", abs(it.env["b"][0, 0] - 2) < 1e-9)
s = it.env["st"].data[0][0]
check("panel sigmae ~ 0", s["sigmae"][0, 0] < 1e-9)
check("panel counts", s["nobs"][0, 0] == N * T
      and s["ngroups"][0, 0] == N)

# correlated effects: alpha_i = 2*xbar_i + u -> FE consistent, RE
# biased up, Hausman rejects
rng = np.random.default_rng(11)
N, T = 60, 8
idv = np.repeat(np.arange(1, N + 1), T)
tm = np.tile(np.arange(1, T + 1), N)
xbar_i = rng.standard_normal(N)
x = xbar_i[idv - 1] + rng.standard_normal(N * T)
alpha = 2 * xbar_i + 0.5 * rng.standard_normal(N)
y = alpha[idv - 1] + 1.0 * x + rng.standard_normal(N * T)
it = run_panel(idv, tm, y, x.reshape(-1, 1))
s = it.env["st"].data[0][0]
check("panel FE recovers 1", abs(s["bfe"][0, 0] - 1) < 0.15)
check("panel RE biased up", s["bre"][0, 0] > s["bfe"][0, 0] + 0.2)
check("panel Hausman rejects", s["hausmanp"][0, 0] < 0.01
      and s["hausmandf"][0, 0] == 1)
check("panel se positive", s["sefe"][0, 0] > 0
      and s["sere"][0, 0] > 0)
check("panel theta in [0,1]", 0 <= s["theta"][0, 0] <= 1)

# uncorrelated effects: both close to truth, Hausman does not reject
rng = np.random.default_rng(23)
alpha = rng.standard_normal(N)
x = rng.standard_normal(N * T)
y = alpha[idv - 1] + 1.0 * x + rng.standard_normal(N * T)
it = run_panel(idv, tm, y, x.reshape(-1, 1))
s = it.env["st"].data[0][0]
check("panel RE recovers 1 (uncorrelated)",
      abs(s["bre"][0, 0] - 1) < 0.15)
check("panel Hausman does not reject", s["hausmanp"][0, 0] > 0.01)
check("panel sigmau near 1", abs(s["sigmau"][0, 0] - 1) < 0.35)

err("panel time-invariant X",
    "[b, st] = panel([1;1;2;2;3;3], [1;2;1;2;1;2], (1:6)', "
    "[5;5;7;7;9;9]);")
err("panel length mismatch",
    "[b, st] = panel((1:6)', (1:6)', (1:5)', (1:6)');")
err("panel two groups",
    "[b, st] = panel([1;1;1;2;2;2], [1;2;3;1;2;3], (1:6)', "
    "sin((1:6)'));")

print(f"phase 787: {PASS} checks passed")
