#!/usr/bin/env python3
"""Phase 368 tests: textbook Black-Scholes values (Hull) + parity."""
import math

from mr import run_source, EvalError


def num(src):
    return float(run_source(src).env["x"][0, 0])


def expect_error(src):
    try:
        run_source(src)
    except EvalError:
        return
    raise AssertionError(f"expected EvalError: {src}")

# S=K=100, r=5%, T=1, sigma=20%: call 10.4506, put 5.5735 (Hull)
src = "[c,p] = blsprice(100,100,0.05,1,0.2); "
assert abs(num(src + "x=c;") - 10.4506) < 1e-3
assert abs(num(src + "x=p;") - 5.5735) < 1e-3
# put-call parity: c - p = S - K exp(-rT) = 100 - 95.1229
assert abs(num(src + "x=c-p;") - (100 - 100 * math.exp(-0.05))) < 1e-9
# delta call 0.6368, put -0.3632; gamma 0.01876; vega 37.524
src = "[dc,dp] = blsdelta(100,100,0.05,1,0.2); "
assert abs(num(src + "x=dc;") - 0.6368) < 1e-3
assert abs(num(src + "x=dp;") + 0.3632) < 1e-3
assert abs(num("[g,gp]=blsgamma(100,100,0.05,1,0.2); x=g;") - 0.01876) < 1e-4
assert abs(num("[v,vp]=blsvega(100,100,0.05,1,0.2); x=v;") - 37.524) < 0.01
# theta call: -S*phi(d1)*sigma/2 - r*K*exp(-rT)*N(d2)
# = -100*0.37524*0.1 - 5*0.95123*0.55962 = -3.7524 - 2.6616 = -6.4140
assert abs(num("[tc,tp]=blstheta(100,100,0.05,1,0.2); x=tc;") + 6.4140) < 0.01
# rho call = K*T*exp(-rT)*N(d2) = 100*0.95123*0.55962 = 53.232
assert abs(num("[rc,rp]=blsrho(100,100,0.05,1,0.2); x=rc;") - 53.232) < 0.01
# expiry payoff and zero-vol forward intrinsic
assert num("[c,p]=blsprice(120,100,0.05,0,0.2); x=c;") == 20
assert num("[c,p]=blsprice(80,100,0.05,0,0.2); x=p;") == 20
# broadcasting over strikes
assert num("[c,p]=blsprice(100,[90 100 110],0.05,1,0.2); x=size(c,2);") == 3
# implied vol round-trips both kinds
assert abs(num("x = impvol(10.4506,100,100,0.05,1);") - 0.2) < 1e-3
assert abs(num("x = impvol(5.5735,100,100,0.05,1,0,'put');") - 0.2) < 1e-3
expect_error("[c,p] = blsprice(-100,100,0.05,1,0.2);")
expect_error("[dc,dp] = blsdelta(100,100,0.05,0,0.2);")
expect_error("x = impvol(200,100,100,0.05,1);")   # above S: no arb-free vol
expect_error("x = impvol(1,100,100,0.05,1,0,'straddle');")
print("phase 368 blsprice/greeks/impvol: all tests passed")
