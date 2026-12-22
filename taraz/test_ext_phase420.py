#!/usr/bin/env python3
"""Phase 420 tests: archtest.

Independent LM recomputation, rejection on seeded GARCH data,
non-rejection on seeded iid normal data, Ljung-Box agreement,
error paths.
"""
import numpy as np
from scipy.stats import chi2

from mr import run_source, EvalError


def env(src):
    return run_source(src).env


def lit(x):
    x = np.asarray(x, dtype=float).ravel()
    return "[" + "; ".join(repr(float(v)) for v in x) + "]"


def expect_error(src):
    try:
        run_source(src)
    except EvalError:
        return
    raise AssertionError(f"expected EvalError: {src}")


rng = np.random.default_rng(31)
n = 1500
e = np.zeros(n)
s2 = np.empty(n)
s2[0] = 1.0
e[0] = rng.normal()
for t in range(1, n):
    s2[t] = 0.05 + 0.15 * e[t - 1] ** 2 + 0.8 * s2[t - 1]
    e[t] = np.sqrt(s2[t]) * rng.normal()
r = env(f"[h, p, stat, info] = archtest({lit(e)}, 'Lags', 5, "
        f"'Mean', 0);")
# Independent recomputation.
e2 = e ** 2
dep = e2[5:]
X = np.column_stack([np.ones(n - 5)] +
                    [e2[5 - i:n - i] for i in range(1, 6)])
beta, *_ = np.linalg.lstsq(X, dep, rcond=None)
resid = dep - X @ beta
r2 = 1 - resid @ resid / ((dep - dep.mean()) ** 2).sum()
assert abs(float(r["stat"][0, 0]) - (n - 5) * r2) < 1e-9
assert abs(float(r["p"][0, 0]) - chi2.sf((n - 5) * r2, 5)) < 1e-12
assert float(r["h"][0, 0]) == 1.0
info = r["info"].data[0][0]
assert float(info["lbP"][0, 0]) < 0.01
assert info["acfSq"].ravel()[0] > 0.1
# iid normal: no ARCH.
iid = np.random.default_rng(4).normal(size=n)
r2v = env(f"[h, p, stat] = archtest({lit(iid)});")
assert float(r2v["h"][0, 0]) == 0.0, r2v["stat"]
assert float(r2v["p"][0, 0]) > 0.05
expect_error(f"archtest({lit(e[:20])});")
expect_error(f"archtest({lit(np.ones(100))});")
expect_error(f"archtest({lit(e)}, 'Lags', 0);")
expect_error("archtest('abc');")
print("phase 420 archtest: all tests passed")
