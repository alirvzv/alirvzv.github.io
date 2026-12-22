#!/usr/bin/env python3
"""Phase 790 tests: logit/probit. Saturated hand values + simulation."""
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


def lit(v):
    return "[" + ";".join(f"{x:.12g}" for x in np.ravel(v)) + "]"


# saturated binary x: x=0 -> 30/100 ones (p0=0.3), x=1 -> 80/100 (p1=0.8)
x = np.concatenate([np.zeros(100), np.ones(100)])
y = np.concatenate([np.ones(30), np.zeros(70),
                    np.ones(80), np.zeros(20)])
it = run_source(f"[b, st] = logit({lit(x)}, {lit(y)});")
b = it.env["b"].ravel()
s = it.env["st"].data[0][0]
check("logit saturated intercept log(3/7)",
      abs(b[0] - np.log(3 / 7)) < 1e-9)
check("logit saturated slope log odds ratio",
      abs(b[1] - np.log((0.8 / 0.2) / (0.3 / 0.7))) < 1e-9)
check("logit odds ratio", abs(s["odds"][1, 0]
                              - (0.8 / 0.2) / (0.3 / 0.7)) < 1e-8)
ame_ref = np.mean([0.3 * 0.7, 0.8 * 0.2]) * b[1]
check("logit margeff hand value",
      abs(s["margeff"][0, 0] - ame_ref) < 1e-9)
check("logit fitted = group rates",
      np.allclose(np.sort(np.unique(np.round(s["fitted"], 10))),
                  [0.3, 0.8], atol=1e-9))

it = run_source(f"[b, st] = probit({lit(x)}, {lit(y)});")
b = it.env["b"].ravel()
s = it.env["st"].data[0][0]
check("probit saturated intercept Phi^-1(0.3)",
      abs(b[0] - st.norm.ppf(0.3)) < 1e-9)
check("probit saturated slope",
      abs(b[1] - (st.norm.ppf(0.8) - st.norm.ppf(0.3))) < 1e-9)
ame_ref = np.mean([st.norm.pdf(st.norm.ppf(0.3)),
                   st.norm.pdf(st.norm.ppf(0.8))]) * b[1]
check("probit margeff hand value",
      abs(s["margeff"][0, 0] - ame_ref) < 1e-9)

# simulation recovery, both links
rng = np.random.default_rng(9)
n = 3000
x = rng.standard_normal(n)
p = 1 / (1 + np.exp(-(-0.5 + 1.2 * x)))
y = (rng.uniform(size=n) < p).astype(float)
it = run_source(f"[b, st] = logit({lit(x)}, {lit(y)});")
b = it.env["b"].ravel()
s = it.env["st"].data[0][0]
check("logit recovers", abs(b[0] + 0.5) < 0.15 and abs(b[1] - 1.2) < 0.15)
check("logit se/p", np.all(s["se"] > 0) and s["p"][1, 0] < 1e-10)
y2 = (rng.standard_normal(n) < -0.3 + 0.9 * x).astype(float)
it = run_source(f"[b, st] = probit({lit(x)}, {lit(y2)});")
b = it.env["b"].ravel()
check("probit recovers", abs(b[0] + 0.3) < 0.12 and abs(b[1] - 0.9) < 0.12)

err("logit separation",
    "[b, st] = logit((1:20)', double((1:20)' > 10));")
err("probit y not binary",
    "[b, st] = probit(sin((1:30)'), (1:30)');")
err("logit y constant",
    "[b, st] = logit(sin((1:30)'), ones(30, 1));")

print(f"phase 790: {PASS} checks passed")
