#!/usr/bin/env python3
"""Phase 622 tests: metaclass reflection.  Expected values are
hand-read from the declarations."""
from mr import run_source, EvalError

SRC = """
classdef Animal < handle
 properties
  Name = 'x'
  Age (1,1) double {mustBeNonnegative} = 0
 end
 events
  Fed
 end
 methods
  function y = speak(obj)
   arguments
    obj
   end
   y = obj.Name;
  end
 end
 methods (Static)
  function y = legs(); y = 4; end
 end
end
classdef Dog < Animal
 properties
  Breed = 'mixed'
 end
end
classdef Rock
 properties
  w = 1
 end
end
d = Dog();
"""


def val(src, var="x"):
    return run_source(SRC + src).env[var]


def num(src):
    return float(val(src)[0, 0])


def expect_error(src):
    try:
        run_source(SRC + src)
    except EvalError:
        return
    raise AssertionError(f"expected EvalError: {src}")


assert val("mc = metaClass(d); x = mc.Name;") == "Dog"
assert val("mc = metaClass(d); x = mc.Superclass;") == "Animal"
assert [r[0] for r in val("mc = metaClass(d); x = mc.Superclasses;").data] \
    == ["Animal", "handle"]
assert [r[0] for r in val("mc = metaClass(d); x = mc.Properties;").data] \
    == ["Name", "Age", "Breed"]
assert [r[0] for r in val("mc = metaClass('Dog'); x = mc.Events;").data] \
    == ["Fed"]
assert bool(val("mc = metaClass(d); x = mc.IsHandle;")[0, 0]) is True
assert bool(val("mc = metaClass('Rock'); x = mc.IsHandle;")[0, 0]) is False
expect_error("mc = metaClass('Nope');")
expect_error("mc = metaClass(3);")

assert val("mp = metaProperty(d, 'Age'); x = mp.DefiningClass;") == "Animal"
assert bool(val("mp = metaProperty(d, 'Age'); x = mp.Inherited;")[0, 0])
assert not bool(val("mp = metaProperty(d, 'Breed'); x = mp.Inherited;")[0, 0])
assert val("mp = metaProperty(d, 'Age'); x = mp.Type;") == "double"
assert [r[0] for r in val("mp = metaProperty(d, 'Age'); "
                           "x = mp.Validators;").data] == \
    ["mustBeNonnegative"]
expect_error("mp = metaProperty(d, 'Tail');")

assert val("mm = metaMethod(d, 'speak'); x = mm.DefiningClass;") == "Animal"
assert bool(val("mm = metaMethod(d, 'speak'); "
                "x = mm.HasArgumentsBlock;")[0, 0])
assert bool(val("mm = metaMethod(d, 'legs'); x = mm.Static;")[0, 0])
assert [r[0] for r in val("mm = metaMethod(d, 'speak'); "
                           "x = mm.Inputs;").data] == ["obj"]
expect_error("mm = metaMethod(d, 'fly');")

assert val("me = metaEvent(d, 'Fed'); x = me.DefiningClass;") == "Animal"
assert bool(val("me = metaEvent(d, 'Fed'); x = me.Inherited;")[0, 0])
assert val("me = metaEvent(d, 'Fed'); x = me.NotifyAccess;") == "public"
expect_error("me = metaEvent(d, 'Shook');")

# classGraph hand count: nodes Animal, Dog, Rock = 3
# edges: Animal->handle, Dog->Animal = 2 (Rock is a value class)
assert num("g = classGraph(); x = g.NodeCount;") == 3
assert num("g = classGraph(); x = g.EdgeCount;") == 2
assert val("g = classGraph(); x = {g.Edges.Child};").data == \
    [["Animal", "Dog"]]
assert val("g = classGraph(); x = {g.Edges.Parent};").data == \
    [["handle", "Animal"]]
assert val("g = classGraph(); x = {g.Nodes.Name};").data == \
    [["Animal", "Dog", "Rock"]]
print("phase 622 metaclass: all tests passed")
