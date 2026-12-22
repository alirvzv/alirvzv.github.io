#!/usr/bin/env python3
"""Phase 188 tests: tobit. Hand-computed values."""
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


# no censoring (lower=-inf): MLE = OLS, sigma = sqrt(SSE/n)
# x=0..4, y=1+2x+e, e=[.2 -.1 -.2 -.1 .2], SSE=0.14
it = run_source("x = (0:4)'; y = 1 + 2*x + [0.2; -0.1; -0.2; -0.1; 0.2];"
                "[b, st] = tobit(x, y, -inf, inf);")
check("tobit uncensored = OLS", np.allclose(it.env["b"].ravel(), [1, 2],
                                           atol=1e-8))
s = it.env["st"].data[0][0]
check("tobit uncensored sigma", np.allclose(s["sigma"], [[np.sqrt(0.14 / 5)]],
                                           atol=1e-6))
check("tobit counts", s["nleft"][0, 0] == 0 and s["nright"][0, 0] == 0
      and s["nobs"][0, 0] == 5)

# simulated censored data: y* = -1 + 1.5x + eps, x~U(0,2), censor at 0
rng = np.random.default_rng(11)
n = 800
x = rng.uniform(0, 2, n)
ystar = -1 + 1.5 * x + rng.standard_normal(n)
y = np.maximum(ystar, 0)
xlit = "[" + ";".join(f"{v:.10g}" for v in x) + "]"
ylit = "[" + ";".join(f"{v:.10g}" for v in y) + "]"
it = run_source(f"[b, st] = tobit({xlit}, {ylit});")
b = it.env["b"].ravel()
s = it.env["st"].data[0][0]
check("tobit recovers coefficients",
      abs(b[0] + 1) < 0.25 and abs(b[1] - 1.5) < 0.2)
check("tobit recovers sigma", abs(s["sigma"][0, 0] - 1) < 0.15)
check("tobit censoring count", s["nleft"][0, 0] == int(np.sum(y == 0))
      and s["nleft"][0, 0] > 50)
check("tobit se positive, p small",
      np.all(s["se"] > 0) and s["p"][1, 0] < 1e-6)
# OLS on censored y is attenuated toward 0; tobit slope is larger
bols = np.polyfit(x, y, 1)[0]
check("tobit beats OLS attenuation", b[1] > bols + 0.1)

# two-sided censoring runs and counts both sides
y2 = np.clip(ystar, -0.5, 1.5)
ylit2 = "[" + ";".join(f"{v:.10g}" for v in y2) + "]"
it = run_source(f"[b, st] = tobit({xlit}, {ylit2}, -0.5, 1.5);")
s = it.env["st"].data[0][0]
check("tobit two-sided counts",
      s["nleft"][0, 0] == int(np.sum(y2 == -0.5))
      and s["nright"][0, 0] == int(np.sum(y2 == 1.5)))

err("tobit y below lower", "[b, st] = tobit((1:10)', [-1; (2:10)']);")
err("tobit lower >= upper", "[b, st] = tobit((1:10)', (1:10)', 5, 5);")
err("tobit all censored", "[b, st] = tobit((1:10)', zeros(10, 1));")
err("tobit bad const", "[b, st] = tobit((1:10)', (1:10)', 0, inf, 'maybe');")

print(f"phase 188: {PASS} checks passed")
