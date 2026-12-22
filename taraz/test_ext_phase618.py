#!/usr/bin/env python3
"""Phase 618 tests: handle identity, deep copy, object graph.
Graph counts are hand-counted from the constructions."""
from mr import run_source, EvalError

SRC = """
classdef Node < handle
 properties
  v = 0
  next = []
  other = []
 end
 methods
  function obj = Node(v); obj.v = v; end
 end
end
classdef Box
 properties
  x = 1
 end
end
"""


def val(src, var="x"):
    return run_source(SRC + src).env[var]


def num(src):
    return float(val(src)[0, 0])


def truth(src):
    return bool(val(src)[0, 0])


def expect_error(src):
    try:
        run_source(SRC + src)
    except EvalError:
        return
    raise AssertionError(f"expected EvalError: {src}")


# identity: alias true, equal-but-distinct false
assert truth("a = Node(1); b = a; x = sameHandle(a, b);")
assert not truth("a = Node(1); b = Node(1); x = sameHandle(a, b);")
assert val("a = Node(1); b = Node(2); x = sameHandle([a b], a);") \
    .tolist() == [[True, False]]
expect_error("x = sameHandle(Box(), Box());")
expect_error("x = sameHandle(3, 3);")

# handleId: stable for an alias, distinct for distinct objects
assert truth("a = Node(1); b = a; x = handleId(a) == handleId(b);")
assert truth("a = Node(1); b = Node(1); x = handleId(a) ~= handleId(b);")
assert val("a = Node(1); b = Node(2); x = size(handleId([a; b]));") \
    .tolist() == [[2.0, 1.0]]

assert truth("x = isHandleClass(Node(1));")
assert not truth("x = isHandleClass(Box());")
assert truth("x = isHandleClass('Node');")
assert not truth("x = isHandleClass(3);")
expect_error("x = isHandleClass('Nope');")

# deepCopy independence: mutating the copy leaves the original
assert num("a = Node(5); cp = deepCopy(a); cp.v = 9; x = a.v;") == 5
assert num("a = Node(5); cp = deepCopy(a); cp.v = 9; x = cp.v;") == 9
assert not truth("a = Node(5); cp = deepCopy(a); x = sameHandle(a, cp);")
# nested object is cloned, not shared with the original
assert num("a = Node(1); a.next = Node(2); cp = deepCopy(a); "
           "cp.next.v = 7; x = a.next.v;") == 2
# sharing inside the graph is preserved in the copy:
# a.next and a.other point to one child; in the copy they still do
assert truth("a = Node(1); c = Node(2); a.next = c; a.other = c; "
             "cp = deepCopy(a); x = sameHandle(cp.next, cp.other);")
assert num("a = Node(1); c = Node(2); a.next = c; a.other = c; "
           "cp = deepCopy(a); cp.next.v = 8; x = cp.other.v;") == 8
# cycle survives: a.next = a, copy's next is the copy itself
assert truth("a = Node(1); a.next = a; cp = deepCopy(a); "
             "x = sameHandle(cp.next, cp);")
# value object inside a handle is copied by value
assert num("a = Node(1); a.other = Box(); cp = deepCopy(a); "
           "cp.other.x = 4; x = a.other.x;") == 1
# deleted handle cannot be copied
expect_error("a = Node(1); delete(a); cp = deepCopy(a);")

# objectGraph hand count: a -> b (next), a -> b (other), b -> a (next)
# nodes: a, b = 2 ; edges: 3
g = ("a = Node(1); b = Node(2); a.next = b; a.other = b; b.next = a; "
     "g = objectGraph(a); ")
assert num(g + "x = g.NodeCount;") == 2
assert num(g + "x = g.EdgeCount;") == 3
assert num(g + "x = g.RootId;") == 1
# depth-first discovery: a.next=b, then b.next=a, then a.other=b
assert val(g + "x = [g.Edges.From];").tolist() == [[1.0, 2.0, 1.0]]
assert val(g + "x = [g.Edges.To];").tolist() == [[2.0, 1.0, 2.0]]
assert val(g + "x = {g.Edges.Via};").data == [['next', 'next', 'other']]
# self-loop: one node, one edge
assert num("a = Node(1); a.next = a; g = objectGraph(a); "
           "x = g.NodeCount;") == 1
assert num("a = Node(1); a.next = a; g = objectGraph(a); "
           "x = g.EdgeCount;") == 1
# root container: two distinct boxes in a cell, no edges between them
assert num("g = objectGraph({Box(), Box()}); x = g.NodeCount;") == 2
assert num("g = objectGraph({Box(), Box()}); x = g.EdgeCount;") == 0
assert num("g = objectGraph({Box(), Box()}); x = g.RootId;") == 0
# no objects at all
assert num("g = objectGraph([1 2 3]); x = g.NodeCount;") == 0
print("phase 618 handleclass: all tests passed")
