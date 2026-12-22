"""Phase 241 tests: blackscholes. Hand values: S=K=100,T=1,r=0,sigma=0.2
gives d1=0.1, d2=-0.1, N(0.1)=0.5398278373, phi(0.1)=0.3969525475."""
from mr import run_source, EvalError


def env(src):
    return run_source(src).env


def close(a, b, tol=1e-7):
    assert abs(float(a) - b) < tol, (a, b)


e = env("[p,d,g,v,t,r] = blackscholes(100,100,1,0,0.2,'call');")
close(e["p"][0, 0], 7.965567455405804)
close(e["d"][0, 0], 0.539827837277029)
close(e["g"][0, 0], 0.0198476273738506)
close(e["v"][0, 0], 39.69525474770118)
close(e["t"][0, 0], -3.969525474770118)
close(e["r"][0, 0], 46.0172162722971)
# Put at r=0, S=K: same price, delta = N(d1)-1, rho negative.
e = env("[p,d,g,v,t,r] = blackscholes(100,100,1,0,0.2,'put');")
close(e["p"][0, 0], 7.965567455405804)
close(e["d"][0, 0], -0.460172162722971)
close(e["r"][0, 0], -53.9827837277029)  # -K*T*N(-d2) = -100*N(0.1)
# Put-call parity with r>0: C - P = S - K*exp(-rT).
e = env("c = blackscholes(120,100,2,0.05,0.3,'call');"
        "p = blackscholes(120,100,2,0.05,0.3,'put');")
import math
close(e["c"][0, 0] - e["p"][0, 0], 120 - 100 * math.exp(-0.1), 1e-9)
# Expiry: intrinsic value; zero vol: discounted intrinsic.
close(env("p = blackscholes(110,100,0,0.05,0.2);")["p"][0, 0], 10.0)
close(env("p = blackscholes(90,100,0,0.05,0.2,'put');")["p"][0, 0], 10.0)
close(env("p = blackscholes(110,100,1,0,0);")["p"][0, 0], 10.0)
# Vectorized over strikes.
e = env("p = blackscholes(100,[90 100 110],1,0.05,0.2);")
assert e["p"].shape == (1, 3) and e["p"][0, 0] > e["p"][0, 1] > e["p"][0, 2]

for bad in ("blackscholes(-100,100,1,0.05,0.2);",
            "blackscholes(100,100,1,0.05,-0.2);",
            "blackscholes(100,100,-1,0.05,0.2);",
            "blackscholes(100,100,1,0.05,0.2,'straddle');"):
    try:
        run_source(bad)
    except EvalError:
        pass
    else:
        raise AssertionError(f"expected EvalError: {bad}")
print("PASS phase241 blackscholes")
