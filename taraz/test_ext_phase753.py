#!/usr/bin/env python3
"""Phase 753 tests: consistenthash. Defining properties checked."""
from mr import run_source, EvalError


def val(src, var="x"):
    return run_source(src).env[var]


def expect_error(src):
    try:
        run_source(src)
    except EvalError:
        return
    raise AssertionError(f"expected EvalError: {src}")


keys = ",".join(f"'key{i}'" for i in range(400))
src = (f"out = consistenthash({{'n1','n2','n3'}}, {{{keys}}}, 200, "
       "'n4'); ")
# Every key assigned to a real node; counts sum to the key count.
counts = list(val(src + "x = out.counts;")[0])
assert sum(counts) == 400
assert val(src + "x = out.ringPoints;")[0, 0] == 600
# Balance with 200 vnodes: no node holds more than 1.6x the mean.
assert val(src + "x = out.loadImbalance;")[0, 0] < 1.6
# Defining property: moved keys all land on the new node, and the
# moved fraction is near 1/4, far below hash-mod-N reshuffling.
moved = val(src + "x = out.movedFraction;")[0, 0]
assert 0.1 < moved < 0.45, moved
modn = val(src + "x = out.modNMovedFraction;")[0, 0]
assert modn > 0.6, modn
assert moved < modn
# Check per-key: unchanged keys keep their node; changed go to n4.
env = run_source(src).env["out"].data[0][0]
old = env["assignment"].data[0]
new = env["newAssignment"].data[0]
assert len(old) == len(new) == 400
for o, nw in zip(old, new):
    assert o == nw or nw == "n4", (o, nw)
assert sum(1 for o, nw in zip(old, new) if o != nw) == \
    int(val(src + "x = out.movedCount;")[0, 0])
# Determinism.
src2 = "out = consistenthash({'a','b'}, {'k1','k2','k3'}, 50); "
assert val(src2 + "x = out.assignment{1};") == \
    val(src2 + "x = out.assignment{1};")
assert val(src2 + "x = out.movedCount;")[0, 0] == 0
expect_error("out = consistenthash({'n1','n1'}, {'k'}, 10);")
expect_error("out = consistenthash({'n1'}, {'k'}, 0);")
expect_error("out = consistenthash({'n1'}, {'k'}, 10, 'n1');")
print("phase 753 consistenthash: all tests passed")
