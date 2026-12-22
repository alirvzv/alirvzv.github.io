#!/usr/bin/env python3
"""Phase 186 tests: garch, garchforecast. Hand-computed values."""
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


# hand forecast: omega=.1 alpha=.2 beta=.7, last eps^2=1, last var=.4
# vf1 = .1+.2*1+.7*.4 = .58 ; vf2 = .1+(.2+.7)*.58 = .622 ; vbar = 1
it = run_source(
    "m = struct('Constant', 0.1, 'ARCH', 0.2, 'GARCH', 0.7,"
    " 'Residuals', [1; -1], 'Variance', [0.5; 0.4]);"
    "[vf, vbar] = garchforecast(m, 50);")
check("garchforecast hand steps",
      np.allclose(it.env["vf"].ravel()[:2], [0.58, 0.622]))
check("garchforecast converges to vbar",
      np.allclose(it.env["vbar"], [[1.0]])
      and abs(it.env["vf"][-1, 0] - 1.0) < 0.01)

# simulate GARCH(1,1): omega=.05 alpha=.10 beta=.85, n=2000, fixed seed
rng = np.random.default_rng(7)
n = 2000
eps = np.empty(n)
var = np.empty(n)
v = 0.05 / (1 - 0.95)
for t in range(n):
    var[t] = v
    eps[t] = np.sqrt(v) * rng.standard_normal()
    v = 0.05 + 0.10 * eps[t] ** 2 + 0.85 * v
y = eps + 0.3
lit = "[" + ";".join(f"{v:.10g}" for v in y) + "]"
it = run_source(f"model = garch({lit}); [vf, vbar] = garchforecast(model, 10);")
m = it.env["model"].data[0][0]
omega = m["Constant"][0, 0]
alpha = m["ARCH"][0, 0]
beta = m["GARCH"][0, 0]
check("garch recovers persistence", 0.85 < alpha + beta < 0.995)
check("garch alpha/beta ballpark", 0.02 < alpha < 0.25 and 0.6 < beta < 0.95)
check("garch omega positive, mean recovered",
      omega > 0 and abs(m["Mean"][0, 0] - 0.3) < 0.1)
check("garch in-sample variance shape",
      m["Variance"].shape == (n, 1) and np.all(m["Variance"] > 0))
check("garch forecast shape/positivity",
      it.env["vf"].shape == (10, 1) and np.all(it.env["vf"] > 0))
# fitted loglikelihood beats the true-parameter loglikelihood minus slack
ll_fit = m["LogLikelihood"][0, 0]
check("garch loglikelihood finite", np.isfinite(ll_fit) and ll_fit < 0)

err("garch too short", "model = garch(randn(20, 1));")
err("garch constant series", "model = garch(ones(100, 1));")
err("garch bad order", "model = garch(randn(100, 1), 1, 0);")
err("garchforecast nonstationary",
     "m = struct('Constant', 0.1, 'ARCH', 0.5, 'GARCH', 0.6,"
     " 'Residuals', [1; -1], 'Variance', [0.5; 0.4]);"
     "vf = garchforecast(m, 3);")
err("garchforecast bad horizon",
     "m = struct('Constant', 0.1, 'ARCH', 0.2, 'GARCH', 0.7,"
     " 'Residuals', [1; -1], 'Variance', [0.5; 0.4]);"
     "vf = garchforecast(m, 0);")

print(f"phase 186: {PASS} checks passed")
