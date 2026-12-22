"""Phase 244 tests: portopt. Hand values: mu=[.1;.2],
Sigma=diag(.04,.09): min-variance w=[9/13,4/13], ret=1.7/13,
var=1/(25+100/9)=0.0276923. Target 0.15 -> w=[.5,.5]."""
import math

from mr import run_source, EvalError


def env(src):
    return run_source(src).env


def close(a, b, tol=1e-6):
    assert abs(float(a) - b) < tol, (a, b)


e = env("[w,ret,risk] = portopt([0.1;0.2], diag([0.04 0.09]));")
close(e["w"][0, 0], 9 / 13)
close(e["w"][1, 0], 4 / 13)
close(e["ret"][0, 0], 1.7 / 13)
close(e["risk"][0, 0], math.sqrt(1 / (25 + 100 / 9)))
e = env("[w,ret,risk] = portopt([0.1;0.2], diag([0.04 0.09]), 0.15);")
close(e["w"][0, 0], 0.5)
close(e["w"][1, 0], 0.5)
close(e["ret"][0, 0], 0.15)
close(e["risk"][0, 0], math.sqrt(0.25 * 0.04 + 0.25 * 0.09))
# Correlated 3-asset case: weights valid, variance beats equal weights.
e = env("mu = [0.08;0.12;0.15];"
        "S = [0.04 0.01 0; 0.01 0.09 0.02; 0 0.02 0.16];"
        "[w,ret,risk] = portopt(mu,S);"
        "eq = ones(3,1)/3; eqrisk = sqrt(eq'*S*eq);")
w = e["w"].ravel()
assert abs(w.sum() - 1) < 1e-9 and (w >= -1e-12).all()
assert e["risk"][0, 0] <= e["eqrisk"][0, 0] + 1e-12
# Single asset.
e = env("[w,ret,risk] = portopt(0.1, 0.04);")
close(e["w"][0, 0], 1.0)
close(e["risk"][0, 0], 0.2)

for bad in ("portopt([0.1;0.2], [0.04 0.2; 0.2 0.09]);",   # not PSD
            "portopt([0.1;0.2], diag([0.04 0.09]), 0.25);",  # target too high
            "portopt([0.1;0.2], diag([0.04 0.09]), 0.05);",  # target too low
            "portopt([0.1;0.2], eye(3));"):                  # dim mismatch
    try:
        run_source(bad)
    except EvalError:
        pass
    else:
        raise AssertionError(f"expected EvalError: {bad}")
print("PASS phase244 portopt")
