#!/usr/bin/env python3
"""Phase 786 tests: ardl. Exact recursion + independent OLS."""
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


# exact ARDL(1,0): y_t = 1 + 0.5 y_{t-1} + 2 x_t, no noise
rng = np.random.default_rng(3)
T = 40
x = rng.standard_normal(T)
y = np.zeros(T)
y[0] = 0.7
for t in range(1, T):
    y[t] = 1 + 0.5 * y[t - 1] + 2 * x[t]
it = run_source(f"[b, st] = ardl({lit(y)}, {lit(x)}, 1, 0);")
b = it.env["b"].ravel()
s = it.env["st"].data[0][0]
check("ardl exact coefs", np.allclose(b, [1, 0.5, 2], atol=1e-9))
check("ardl longrun = 2/(1-0.5) = 4",
      abs(s["longrun"][0, 0] - 4) < 1e-9)
check("ardl exact r2=1 sigma=0",
      abs(s["r2"][0, 0] - 1) < 1e-12 and s["sigma"][0, 0] < 1e-9)
check("ardl nobs", s["nobs"][0, 0] == T - 1)

# ARDL(2,1) with noise vs independent numpy OLS on the same design
rng = np.random.default_rng(7)
T = 300
x = rng.standard_normal(T)
y = np.zeros(T)
for t in range(2, T):
    y[t] = (0.5 + 0.6 * y[t - 1] - 0.2 * y[t - 2]
            + 1.5 * x[t] - 0.5 * x[t - 1] + 0.3 * rng.standard_normal())
it = run_source(f"[b, st] = ardl({lit(y)}, {lit(x)}, 2, 1);")
b = it.env["b"].ravel()
D = np.column_stack([np.ones(T - 2), y[1:-1], y[:-2], x[2:], x[1:-1]])
b_ref, *_ = np.linalg.lstsq(D, y[2:], rcond=None)
check("ardl matches independent OLS", np.allclose(b, b_ref, atol=1e-9))
s = it.env["st"].data[0][0]
lr_ref = (b_ref[3] + b_ref[4]) / (1 - b_ref[1] - b_ref[2])
check("ardl longrun formula", abs(s["longrun"][0, 0] - lr_ref) < 1e-9)
check("ardl recovers truth loosely",
      abs(b[1] - 0.6) < 0.15 and abs(b[3] - 1.5) < 0.15)
check("ardl se/p sane", np.all(s["se"] > 0) and s["p"][3, 0] < 1e-8)

# pure AR via empty X
it = run_source(f"[b, st] = ardl({lit(y)}, [], 2);")
check("ardl pure AR runs", it.env["b"].shape == (3, 1))

err("ardl p=0", "[b, st] = ardl((1:30)', (1:30)', 0);")
err("ardl too short", "[b, st] = ardl((1:4)', (1:4)', 2, 2);")
err("ardl length mismatch", "[b, st] = ardl((1:30)', (1:20)');")
err("ardl nan", "[b, st] = ardl([1;2;nan;4;5;6;7;8], (1:8)');")

print(f"phase 786: {PASS} checks passed")
