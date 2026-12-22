#!/usr/bin/env python3
"""Phase 221 tests: multiobj epsilon-constraint. Hand-computed."""
import numpy as np
from mr import run_source, EvalError

def env(src):
    return run_source(src).env

def expect_error(src):
    try:
        run_source(src)
    except EvalError:
        return
    raise AssertionError(f"expected EvalError: {src}")

# min (x, y) s.t. x+y>=1, 0<=x,y<=1: Pareto front is x+y=1.
# Grid 5 over y in [0,1] gives y = 1,.75,.5,.25,0 -> 5 points.
e = env("[X,F,info]=multiobj([1 0;0 1],[-1 -1],-1,[0 0],[1 1]);")
F, X = e["F"], e["X"]
assert F.shape == (5, 2), F
assert np.allclose(F.sum(axis=1), 1.0, atol=1e-7), F
assert np.allclose(F[:, 0], [0, .25, .5, .75, 1], atol=1e-7), F
assert np.allclose(X, F, atol=1e-7)
assert np.allclose(e["info"].data[0][0]["ideal"], [[0, 0]])
assert e["info"].data[0][0]["nPareto"][0, 0] == 5

# Three objectives, x+y+z>=1 on the unit cube: every returned point
# lies on x+y+z=1 and none dominates another.
e = env("[X,F]=multiobj(eye(3),[-1 -1 -1],-1,[0 0 0],[1 1 1],"
        "'Grid',3);")
F = e["F"]
assert np.allclose(F.sum(axis=1), 1.0, atol=1e-6), F
for i in range(len(F)):
    for j in range(len(F)):
        if i != j:
            assert not (np.all(F[j] <= F[i] + 1e-9)
                        and np.any(F[j] < F[i] - 1e-9))

# Equality option: x+y=2, min (x,y), 0<=x,y<=2 -> front x+y=2.
e = env("[X,F]=multiobj([1 0;0 1],[],[],[0 0],[2 2],"
        "'Aeq',[1 1],'Beq',2,'Grid',3);")
assert np.allclose(e["F"].sum(axis=1), 2.0, atol=1e-7), e["F"]

expect_error("multiobj([1 0],[],[],[0 0],[1 1]);")          # one goal
expect_error("multiobj([1 0;0 1],[1 1 1],1,[0 0],[1 1]);")  # bad A
expect_error("multiobj([1 0;0 1],[1 1],-1,[0 0],[1 1]);")   # infeasible
expect_error("multiobj([1 0;0 1],[],[],[0 0],[1 1],'Grid',1);")
print("phase221 ok")
