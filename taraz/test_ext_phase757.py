#!/usr/bin/env python3
"""Phase 757 tests: crdt. Merges computed by hand."""
from mr import run_source, EvalError


def val(src, var="x"):
    return run_source(src).env[var]


def expect_error(src):
    try:
        run_source(src)
    except EvalError:
        return
    raise AssertionError(f"expected EvalError: {src}")


# G-Counter: componentwise max [3 4 5], value 12. Commutative.
src = "out = crdt('gcounter', [3 1 0], [2 4 5]); "
assert list(val(src + "x = out.merged;")[0]) == [3, 4, 5]
assert val(src + "x = out.value;")[0, 0] == 12
src_r = "out = crdt('gcounter', [2 4 5], [3 1 0]); "
assert val(src_r + "x = out.value;")[0, 0] == 12
# Idempotent: merging a state with itself changes nothing.
src_i = "out = crdt('gcounter', [3 4 5], [3 4 5]); "
assert val(src_i + "x = out.value;")[0, 0] == 12
# PN-Counter: P max [5 3], N max [1 2] -> value 8-3=5.
src2 = "out = crdt('pncounter', [5 1; 1 0], [2 3; 0 2]); "
merged = val(src2 + "x = out.merged;")
assert [list(r) for r in merged] == [[5, 3], [1, 2]]
assert val(src2 + "x = out.value;")[0, 0] == 5
# OR-Set add-wins: replica A added a@r1:1 and b@r1:2; replica B
# removed the observed a (tombstone r1:1) but concurrently re-added
# a@r2:1, so a survives; b untouched. Elements {a, b}.
src3 = ("out = crdt('orset', {'a@r1:1','b@r1:2'}, {}, "
        "{'a@r2:1'}, {'r1:1'}); ")
assert val(src3 + "x = out.size;")[0, 0] == 2
assert val(src3 + "x = out.elements{1};") == "a"
assert val(src3 + "x = out.elements{2};") == "b"
# Without the concurrent re-add, the remove wins: elements {b}.
src4 = ("out = crdt('orset', {'a@r1:1','b@r1:2'}, {}, "
        "{}, {'r1:1'}); ")
assert val(src4 + "x = out.size;")[0, 0] == 1
assert val(src4 + "x = out.elements{1};") == "b"
# LWW: later timestamp wins; equal timestamps break by node id.
src5 = "out = crdt('lww', 'old', 10, 1, 'new', 12, 2); "
assert val(src5 + "x = out.value;") == "new"
src6 = "out = crdt('lww', 'from1', 10, 1, 'from2', 10, 2); "
assert val(src6 + "x = out.value;") == "from2"
src6r = "out = crdt('lww', 'from2', 10, 2, 'from1', 10, 1); "
assert val(src6r + "x = out.value;") == "from2"
expect_error("out = crdt('gcounter', [1 -1], [0 0]);")
expect_error("out = crdt('orset', {'notag'}, {}, {}, {});")
expect_error("out = crdt('gset', [1], [2]);")
print("phase 757 crdt: all tests passed")
