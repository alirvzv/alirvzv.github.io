#!/usr/bin/env python3
"""Phase 223 tests: flowshopneh / flowshopcds. Hand-computed."""
import itertools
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

# P totals 5,6,5 -> NEH order 2,1,3. Insert 1: [2,1] ms 8 beats
# [1,2] ms 9. Insert 3: [2,1,3] ms 10 beats 11 and 12.
# CDS (m=2, Johnson a=[3,2,4], b=[2,4,1]) also gives [2,1,3].
for fn in ("flowshopneh", "flowshopcds"):
    e = env(f"[seq,ms,C]={fn}([3 2;2 4;4 1]);")
    assert e["seq"].ravel().tolist() == [2.0, 1.0, 3.0], (fn, e["seq"])
    assert e["ms"][0, 0] == 10.0, (fn, e["ms"])
    assert np.allclose(e["C"], [[2, 6], [5, 8], [9, 10]]), e["C"]

# NEH on a 4x3 instance must not beat the brute-force optimum and
# must return a genuine permutation with a consistent makespan.
P = [[5, 2, 4], [3, 6, 2], [4, 4, 5], [2, 3, 6]]
def ms_of(seq):
    C = np.zeros((len(seq), 3))
    for i, j in enumerate(seq):
        for k in range(3):
            C[i, k] = max(C[i-1, k] if i else 0,
                          C[i, k-1] if k else 0) + P[j][k]
    return C[-1, -1]
opt = min(ms_of(list(s)) for s in itertools.permutations(range(4)))
e = env("[seq,ms]=flowshopneh([5 2 4;3 6 2;4 4 5;2 3 6]);")
seq = [int(v) - 1 for v in e["seq"].ravel()]
assert sorted(seq) == [0, 1, 2, 3]
assert e["ms"][0, 0] == ms_of(seq) >= opt

# Single machine CDS = SPT, makespan = total.
e = env("[seq,ms]=flowshopcds([4;1;3]);")
assert e["seq"].ravel().tolist() == [2.0, 3.0, 1.0]
assert e["ms"][0, 0] == 8.0
# Single job.
e = env("[seq,ms,C]=flowshopneh([2 5 1]);")
assert e["seq"].ravel().tolist() == [1.0] and e["ms"][0, 0] == 8.0

expect_error("flowshopneh([1 -2;3 4]);")   # negative time
expect_error("flowshopcds([]);")           # empty
expect_error("flowshopneh('x');")          # not numeric
print("phase223 ok")
