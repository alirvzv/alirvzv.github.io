"""Phase 249 tests: pagerank. Hand values: 2-cycle -> [0.5;0.5];
3-cycle -> uniform; A=[0 1;0 0] (node 2 dangling), d=0.85:
r2=0.925/1.425=0.64912281, r1=0.35087719."""
from mr import run_source, EvalError


def env(src):
    return run_source(src).env


def close(a, b, tol=1e-9):
    assert abs(float(a) - b) < tol, (a, b)


e = env("r = pagerank([0 1;1 0]);")
close(e["r"][0, 0], 0.5)
close(e["r"][1, 0], 0.5)
e = env("[r,it] = pagerank([0 1 0;0 0 1;1 0 0]);")
for i in range(3):
    close(e["r"][i, 0], 1 / 3)
assert e["it"][0, 0] >= 1
e = env("r = pagerank([0 1;0 0],0.85);")
close(e["r"][0, 0], 0.3508771929824561)
close(e["r"][1, 0], 0.6491228070175439)
# Single dangling node and damping=0 (uniform).
close(env("r = pagerank(0);")["r"][0, 0], 1.0)
e = env("r = pagerank([0 1 0;0 0 1;1 0 0],0);")
for i in range(3):
    close(e["r"][i, 0], 1 / 3)
# Weighted links + sum-to-one on a bigger graph.
e = env("A = [0 2 1 0; 0 0 1 1; 1 0 0 1; 1 1 0 0]; r = pagerank(A);")
close(e["r"].sum(), 1.0)
assert (e["r"] > 0).all()

for bad in ("pagerank([0 -1;1 0]);",        # negative weight
            "pagerank([0 1 0;1 0 0]);",     # non-square
            "pagerank([0 1;1 0],1);",       # damping = 1
            "pagerank([0 1;1 0],-0.5);"):
    try:
        run_source(bad)
    except EvalError:
        pass
    else:
        raise AssertionError(f"expected EvalError: {bad}")
print("PASS phase249 pagerank")
