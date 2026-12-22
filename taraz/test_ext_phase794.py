#!/usr/bin/env python3
"""Phase 794 tests: rdd. Exact piecewise linear + noisy recovery."""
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


# exact: left y = 1 + 2x, right y = 4 - x, cutoff 0 -> tau = 3
x = np.linspace(-1, 1, 201)
y = np.where(x < 0, 1 + 2 * x, 4 - x)
it = run_source(f"[tau, st] = rdd({lit(x)}, {lit(y)}, 0, 0.5);")
s = it.env["st"].data[0][0]
check("rdd exact jump 3", abs(it.env["tau"][0, 0] - 3) < 1e-9)
check("rdd exact intercepts",
      abs(s["interceptleft"][0, 0] - 1) < 1e-9
      and abs(s["interceptright"][0, 0] - 4) < 1e-9)
check("rdd exact slopes",
      abs(s["slopeleft"][0, 0] - 2) < 1e-9
      and abs(s["sloperight"][0, 0] + 1) < 1e-9)
check("rdd counts", s["nleft"][0, 0] == 50 and s["nright"][0, 0] == 51)

# no jump, smooth curve: tau near 0
y2 = 1 + x + x ** 2
it = run_source(f"[tau, st] = rdd({lit(x)}, {lit(y2)}, 0, 0.4);")
check("rdd no jump on smooth curve",
      abs(it.env["tau"][0, 0]) < 0.05)

# noisy recovery with default bandwidth
rng = np.random.default_rng(8)
n = 4000
x = rng.uniform(-1, 1, n)
y = 1 + x + 2.5 * (x >= 0) + 0.3 * rng.standard_normal(n)
it = run_source(f"[tau, st] = rdd({lit(x)}, {lit(y)}, 0);")
s = it.env["st"].data[0][0]
check("rdd recovers 2.5", abs(it.env["tau"][0, 0] - 2.5) < 0.2)
check("rdd se/p sane", s["se"][0, 0] > 0 and s["p"][0, 0] < 1e-10)
check("rdd default h positive", s["h"][0, 0] > 0)

err("rdd bandwidth too small",
    "[tau, st] = rdd(linspace(-1,1,21)', linspace(-1,1,21)', 0, "
    "0.01);")
err("rdd negative h",
    "[tau, st] = rdd(linspace(-1,1,21)', linspace(-1,1,21)', 0, -1);")

print(f"phase 794: {PASS} checks passed")
