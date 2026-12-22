#!/usr/bin/env python3
"""Phase 774 tests: impliedvol (smile inversion).

Prices were generated from known vols 0.25/0.20/0.22 at strikes
90/100/110 (S=100, T=1, r=0.05, call) with an independent
Black-Scholes evaluation; inversion must recover them, and the
quadratic smile in log-moneyness must pass through all three.
"""
import math

from mr import run_source, EvalError


def run(src):
    env = run_source(src).env
    return env["vols"], env["info"].data[0][0]


def field(info, name):
    return float(info[name][0, 0].real)


def expect_error(src):
    try:
        run_source(src)
    except EvalError:
        return
    raise AssertionError(f"expected EvalError: {src}")


vols, info = run(
    "[vols, info] = impliedvol([18.140762950606238 "
    "10.450583572185565 6.8330484199715045], 100, [90 100 110],"
    " 1, 0.05);")
got = [float(v) for v in vols[0]]
for g, expected in zip(got, (0.25, 0.20, 0.22)):
    assert abs(g - expected) < 1e-9, (g, expected)
assert abs(field(info, "forward") - 100 * math.exp(0.05)) < 1e-10
resid = [float(v) for v in info["smileResiduals"][0]]
assert max(abs(v) for v in resid) < 1e-9
# ATM vol from the quadratic at log(K/F)=0 lies near the 0.20 point
# (F = 105.13, so it interpolates between strikes 100 and 110).
assert 0.19 < field(info, "atmVol") < 0.22
# Put inversion: price from sigma=0.3, S=K=100, T=0.5, r=0.02.
# Independent value via put-call parity from the call price.
d1 = (0.02 + 0.5 * 0.09) * 0.5 / (0.3 * math.sqrt(0.5))
d2 = d1 - 0.3 * math.sqrt(0.5)
ncdf = lambda x: 0.5 * (1 + math.erf(x / math.sqrt(2)))
call = 100 * ncdf(d1) - 100 * math.exp(-0.01) * ncdf(d2)
put = call - 100 + 100 * math.exp(-0.01)
vols, info = run(f"[vols, info] = impliedvol({put!r}, 100, 100,"
                 " 0.5, 0.02, 'put');")
assert abs(float(vols[0, 0]) - 0.3) < 1e-9
# Price at intrinsic value gives zero vol, not an error.
vols, _ = run("[vols, info] = impliedvol(4.877057549928594, 100,"
              " 100, 1, 0.05);")
assert float(vols[0, 0]) < 1e-6
# Arbitrage-violating prices are rejected.
expect_error("[vols, info] = impliedvol(1, 100, 90, 1, 0.05);")
expect_error("[vols, info] = impliedvol(150, 100, 90, 1, 0.05);")
expect_error("[vols, info] = impliedvol([1 2], 100, [90 100 110],"
             " 1, 0.05);")
expect_error("[vols, info] = impliedvol(10, 100, 100, 0, 0.05);")
print("phase 774 impliedvol: all tests passed")
