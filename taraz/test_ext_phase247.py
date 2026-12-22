"""Phase 247 tests: particlefilter. Statistical checks with fixed
seed: a constant signal at 5 must be tracked; ESS stays in [1,N];
same seed reproduces exactly."""
from mr import run_source, EvalError


def env(src):
    return run_source(src).env


e = env("y = 5*ones(1,60);"
        "[xh,ess] = particlefilter(y,2000,42,0.1,1,0);")
assert e["xh"].shape == (1, 60) and e["ess"].shape == (1, 60)
assert abs(e["xh"][0, -1] - 5.0) < 0.3, e["xh"][0, -1]
assert abs(e["xh"][0, -10:].mean() - 5.0) < 0.2
assert (e["ess"] >= 1).all() and (e["ess"] <= 2000).all()
# Ramp tracking with small state noise.
e = env("y = 0.1*(1:50); [xh,ess] = particlefilter(y,2000,7,0.2,0.3,0);")
assert abs(e["xh"][0, -1] - 5.0) < 0.5, e["xh"][0, -1]
# Determinism under fixed seed.
e = env("y = [1 2 1.5 2.5 2];"
        "a = particlefilter(y,500,3,0.3,0.5);"
        "b = particlefilter(y,500,3,0.3,0.5);")
assert (e["a"] == e["b"]).all()

for bad in ("particlefilter([1 2 3],5);",            # N too small
            "particlefilter([],100);",               # empty y
            "particlefilter([1 2 3],100,0,0,1);",    # sigmaState = 0
            "particlefilter([1 2 3],100,0,0.3,-1);"):
    try:
        run_source(bad)
    except EvalError:
        pass
    else:
        raise AssertionError(f"expected EvalError: {bad}")
print("PASS phase247 particlefilter")
