#!/usr/bin/env python3
"""Phase 224 tests: vrpsavings Clarke-Wright. Hand-computed."""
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

# Depot (0,0); customers (1,0) node2, (2,0) node3, (0,3) node4.
# Savings: s(2,3)=1+2-1=2 (largest), s(3,4)=2+3-sqrt13=1.39,
# s(2,4)=1+3-sqrt10=0.84. Capacity 2 merges 2-3 first; node 4
# then cannot join (load would be 3). Total = (1+1+2) + (3+3) = 10.
D = ("[0 1 2 3; 1 0 1 3.1622776601683795; "
     "2 1 0 3.605551275463989; 3 3.1622776601683795 "
     "3.605551275463989 0]")
e = env(f"[routes,total,info]=vrpsavings({D},[1 1 1],2);")
cells = [c.ravel().tolist() for c in e["routes"].data[0]]
assert cells == [[1.0, 2.0, 3.0, 1.0], [1.0, 4.0, 1.0]], cells
assert abs(e["total"][0, 0] - 10.0) < 1e-9, e["total"]
assert e["info"].data[0][0]["nRoutes"][0, 0] == 2
assert np.allclose(e["info"].data[0][0]["loads"], [[2, 1]])

# Ample capacity: best savings chain 2-3 then 3-4 joins all:
# route 1-2-3-4-1, total 1+1+sqrt13+3 = 8.605551275463989.
e = env(f"[routes,total]=vrpsavings({D},[1 1 1],10);")
cells = [c.ravel().tolist() for c in e["routes"].data[0]]
assert cells == [[1.0, 2.0, 3.0, 4.0, 1.0]], cells
assert abs(e["total"][0, 0] - 8.605551275463989) < 1e-9

# One customer: out and back.
e = env("[routes,total]=vrpsavings([0 5;5 0],3,3);")
assert e["routes"].data[0][0].ravel().tolist() == [1.0, 2.0, 1.0]
assert e["total"][0, 0] == 10.0

expect_error(f"vrpsavings({D},[1 1 5],2);")     # demand > capacity
expect_error("vrpsavings([0 1 2;1 0 1],[1],2);")  # D not square
expect_error("vrpsavings([0 -1;-1 0],[1],2);")    # negative distance
expect_error(f"vrpsavings({D},[1 1],2);")         # demand length
print("phase224 ok")
