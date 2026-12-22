"""Phase 248 tests: svdimg. Hand values: diag(3,1), k=1 ->
B=diag(3,0), relErr=1/sqrt(10), energy=9/10."""
import math

from mr import run_source, EvalError


def env(src):
    return run_source(src).env


def close(a, b, tol=1e-12):
    assert abs(float(a) - b) < tol, (a, b)


e = env("[B,err,en] = svdimg([3 0;0 1],1);")
close(e["B"][0, 0], 3.0)
close(e["B"][1, 1], 0.0)
close(e["err"][0, 0], 1 / math.sqrt(10))
close(e["en"][0, 0], 0.9)
# Full rank: exact reconstruction.
e = env("A = [1 2 3; 4 5 6]; [B,err,en] = svdimg(A,2);")
assert abs(e["B"] - e["A"]).max() < 1e-12
close(e["err"][0, 0], 0.0)
close(e["en"][0, 0], 1.0)
# Rank-1 matrix is exact at k=1; k=0 gives zeros, err 1, energy 0.
e = env("[B,err,en] = svdimg([1 2;2 4],1);")
close(e["err"][0, 0], 0.0)
e = env("[B,err,en] = svdimg([3 0;0 1],0);")
assert (e["B"] == 0).all()
close(e["err"][0, 0], 1.0)
close(e["en"][0, 0], 0.0)
# Zero matrix edge case.
e = env("[B,err,en] = svdimg(zeros(3,4),2);")
close(e["err"][0, 0], 0.0)
close(e["en"][0, 0], 1.0)
# Error decreases with k on a generic matrix.
e = env("A = [2 1 0; 1 3 1; 0 1 2];"
        "[b1,e1] = svdimg(A,1); [b2,e2] = svdimg(A,2);")
assert e["e1"][0, 0] > e["e2"][0, 0] > 0

for bad in ("svdimg([3 0;0 1],3);",       # k > min(size)
            "svdimg([3 0;0 1],-1);",
            "svdimg([3 0;0 1],1.5);",
            "svdimg([],1);"):
    try:
        run_source(bad)
    except EvalError:
        pass
    else:
        raise AssertionError(f"expected EvalError: {bad}")
print("PASS phase248 svdimg")
