"""Phase 245 tests: garchfc. Hand values: omega=1, alpha=.1, beta=.8,
lastVar=10, lastResid=2: v1=1+.4+8=9.4, v2=1+.9*9.4=9.46,
v3=1+.9*9.46=9.514; long-run variance 1/(1-.9)=10."""
import math

from mr import run_source, EvalError


def env(src):
    return run_source(src).env


def close(a, b, tol=1e-12):
    assert abs(float(a) - b) < tol, (a, b)


e = env("[v,s] = garchfc(1,0.1,0.8,10,2,3);")
assert e["v"].shape == (3, 1)
close(e["v"][0, 0], 9.4)
close(e["v"][1, 0], 9.46)
close(e["v"][2, 0], 9.514)
close(e["s"][0, 0], math.sqrt(9.4))
# Mean reversion to long-run variance 10 from above.
e = env("v = garchfc(1,0.1,0.8,20,0,200);")
assert e["v"][0, 0] > 10
close(e["v"][-1, 0], 10.0, 1e-6)
# alpha=0: v1 = omega + beta*lastVar regardless of resid.
close(env("v = garchfc(2,0,0.5,8,99,1);")["v"][0, 0], 6.0)

for bad in ("garchfc(1,0.5,0.5,10,2,3);",    # alpha+beta = 1
            "garchfc(1,0.6,0.5,10,2,3);",    # alpha+beta > 1
            "garchfc(0,0.1,0.8,10,2,3);",    # omega = 0
            "garchfc(1,0.1,0.8,10,2,0);",    # horizon = 0
            "garchfc(1,-0.1,0.8,10,2,3);"):
    try:
        run_source(bad)
    except EvalError:
        pass
    else:
        raise AssertionError(f"expected EvalError: {bad}")
print("PASS phase245 garchfc")
