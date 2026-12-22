#!/usr/bin/env python3
"""Phase 185 tests: nlinfit, nlparci. Hand-computed values."""
import numpy as np
from scipy import stats as st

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


# exact exponential: beta = [2; 0.5], residuals ~ 0
it = run_source("[beta, R, J, CovB, MSE] = nlinfit((0:5)', "
                "2*exp(0.5*(0:5)'), @(b, X) b(1)*exp(b(2)*X), [1; 0]);")
check("nlinfit recovers beta",
      np.allclose(it.env["beta"].ravel(), [2, 0.5], atol=1e-8))
check("nlinfit residuals vanish", np.max(np.abs(it.env["R"])) < 1e-8
      and it.env["MSE"][0, 0] < 1e-16)
# J columns: d/db1 = exp(0.5x), d/db2 = 2x exp(0.5x)
x = np.arange(6.)
check("nlinfit Jacobian",
      np.allclose(it.env["J"][:, 0], np.exp(0.5 * x), atol=1e-5)
      and np.allclose(it.env["J"][:, 1], 2 * x * np.exp(0.5 * x), atol=1e-5))

# linear-in-parameters model equals OLS: y = 1 + 2x + e, e known
# x = 0..4, e = [0.2 -0.1 -0.2 -0.1 0.2] (sums to 0, x'e = 0) -> beta exact
it = run_source("x = (0:4)'; y = 1 + 2*x + [0.2; -0.1; -0.2; -0.1; 0.2];"
                "[beta, R, J, CovB, MSE] = nlinfit(x, y, "
                "@(b, X) b(1) + b(2)*X, [0; 0]);")
check("nlinfit linear model beta",
      np.allclose(it.env["beta"].ravel(), [1, 2], atol=1e-10))
# SSE = 0.04+0.01+0.04+0.01+0.04 = 0.14, MSE = 0.14/3
check("nlinfit MSE", np.allclose(it.env["MSE"], [[0.14 / 3]]))
# CovB = MSE * inv([5 10; 10 30]) = MSE/50 * [30 -10; -10 5]
check("nlinfit CovB", np.allclose(
    it.env["CovB"], (0.14 / 3) / 50 * np.array([[30, -10], [-10, 5]])))

# nlparci hand value: beta=2, n=4, p=1, CovB=0.25, t(0.975,3)=3.1824
it = run_source("ci = nlparci(2, [1; -1; 1; -1], 'covar', 0.25);")
half = st.t.ppf(0.975, 3) * 0.5
check("nlparci covar form", np.allclose(it.env["ci"], [[2 - half, 2 + half]]))
# jacobian form: J = ones(4,1), R as above -> MSE = 4/3, CovB = (4/3)/4 = 1/3
it = run_source("ci = nlparci(2, [1; -1; 1; -1], 'jacobian', ones(4, 1));")
half = st.t.ppf(0.975, 3) * np.sqrt(1 / 3)
check("nlparci jacobian form",
      np.allclose(it.env["ci"], [[2 - half, 2 + half]]))
# wider alpha -> narrower interval
it = run_source("ci = nlparci(2, [1; -1; 1; -1], 'covar', 0.25, "
                "'alpha', 0.10);")
half = st.t.ppf(0.95, 3) * 0.5
check("nlparci alpha", np.allclose(it.env["ci"], [[2 - half, 2 + half]]))

err("nlinfit model not handle", "[b, R] = nlinfit((1:5)', (1:5)', 3, 1);")
err("nlinfit wrong output size",
     "[b, R] = nlinfit((1:5)', (1:5)', @(b, X) b(1), 1);")
err("nlparci missing covar/jacobian", "ci = nlparci(2, [1; -1; 1; -1]);")
err("nlparci bad alpha",
     "ci = nlparci(2, [1; -1; 1; -1], 'covar', 0.25, 'alpha', 2);")
err("nlparci covb size",
     "ci = nlparci([2; 1], [1; -1; 1; -1; 0], 'covar', 0.25);")

print(f"phase 185: {PASS} checks passed")
