#!/usr/bin/env python3
"""Phase 826 tests: alonsoland bid rent. Hand-computed."""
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

# alpha=0.5 -> K=0.5. y=100, tau=2, u=10.
# d=0: R=[0.5*100/10]^2=25, lot=0.5*100/25=2, density=0.5,
# gradient=-tau*R/(alpha*y)=-2*25/50=-1.
# d=10: net=80, R=[0.5*80/10]^2=16, lot=0.5*80/16=2.5.
# d=20: net=60, R=9, lot=30/9=3.3333.
e = env("[rent,info]=alonsoland(100,2,10,0.5,1,[0 10 20]);")
assert np.allclose(e["rent"], [[25, 16, 9]])
info = e["info"].data[0][0]
assert np.allclose(info["lotSize"], [[2, 2.5, 10 / 3]])
assert np.allclose(info["density"], [[0.5, 0.4, 0.3]])
assert abs(info["gradient"][0, 0] + 1.0) < 1e-12
# Edge: R=1 -> [0.5*net/10]^2=1 -> net=20 -> d=(100-20)/2=40.
assert abs(info["cityEdge"][0, 0] - 40.0) < 1e-9
assert np.allclose(info["insideCity"], [[1, 1, 1]])

# Beyond the edge / income exhausted: d=45 net=10, R=0.25 < 1
# (outside city); d=50 net=0 -> rent 0.
e = env("[rent,info]=alonsoland(100,2,10,0.5,1,[45 50]);")
assert np.allclose(e["rent"], [[0.25, 0.0]])
assert np.allclose(e["info"].data[0][0]["insideCity"], [[0, 0]])

# Rent falls and lot size rises with distance (Alonso gradient).
e = env("[rent,info]=alonsoland(100,2,10,0.3,1,0:5:40);")
assert np.all(np.diff(e["rent"].ravel()) < 0)
assert np.all(np.diff(
    e["info"].data[0][0]["lotSize"].ravel()) > 0)

expect_error("alonsoland(100,2,10,1,1,0);")     # alpha=1
expect_error("alonsoland(100,2,10,0,1,0);")     # alpha=0
expect_error("alonsoland(-100,2,10,0.5,1,0);")  # income
expect_error("alonsoland(100,2,10,0.5,1,-1);")  # distance
print("phase826 ok")
