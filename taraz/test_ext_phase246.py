"""Phase 246 tests: rtsmooth (kalmansmooth is a core name).
Hand values: scalar random walk, Q=0, R=1, x0=0, P0=1, y=[2 2]:
posterior mean 4/3 at both times, variance 1/3 at both times."""
from mr import run_source, EvalError


def env(src):
    return run_source(src).env


def close(a, b, tol=1e-12):
    assert abs(float(a) - b) < tol, (a, b)


e = env("[xs,pd] = rtsmooth([2 2],1,1,0,1,0,1);")
close(e["xs"][0, 0], 4 / 3)
close(e["xs"][0, 1], 4 / 3)
close(e["pd"][0, 0], 1 / 3)
close(e["pd"][0, 1], 1 / 3)
# Single observation: K=1/2, xs=1, P=1/2.
e = env("[xs,pd] = rtsmooth(2,1,1,0,1,0,1);")
close(e["xs"][0, 0], 1.0)
close(e["pd"][0, 0], 0.5)
# Noiseless-ish observation (R tiny) tracks y; smoother variance
# never exceeds filtered intuition: pd positive and finite.
e = env("y = [0 1 2 3 4]; [xs,pd] = rtsmooth(y,1,1,0.01,0.0001,0,1);")
for t in range(5):
    assert abs(e["xs"][0, t] - t) < 0.05, (t, e["xs"][0, t])
    assert 0 <= e["pd"][0, t] < 0.01
# 2-D constant-velocity model runs and beats raw position noise scale.
e = env("A = [1 1; 0 1]; C = [1 0]; y = [0 1.1 1.9 3.05 3.95];"
        "[xs,pd] = rtsmooth(y,A,C,0.001*eye(2),0.04,[0;0],eye(2));")
assert e["xs"].shape == (2, 5) and e["pd"].shape == (2, 5)
assert abs(e["xs"][1, -1] - 1.0) < 0.2          # velocity ~ 1
assert abs(e["xs"][0, -1] - 4.0) < 0.2

for bad in ("rtsmooth([2 2],1,1,0,-1,0,1);",          # R not pos-def
            "rtsmooth([2 2],eye(2),1,0,1,0,1);",       # dim mismatch
            "rtsmooth([2 2],1,1,-0.5,1,0,1);",         # Q not PSD
            "rtsmooth([2;2],1,1,0,1,0,1);"):           # y wrong orientation
    try:
        run_source(bad)
    except EvalError:
        pass
    else:
        raise AssertionError(f"expected EvalError: {bad}")
print("PASS phase246 rtsmooth")
