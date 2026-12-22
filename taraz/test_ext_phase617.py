#!/usr/bin/env python3
"""Phase 617 tests: superclasses/classInfo/methodInfo/propertyInfo.
Expected values are read off the classdef declarations by hand."""
from mr import run_source, EvalError

SRC = """
classdef Animal < handle
 properties
  Name = 'x'
  Age (1,1) double {mustBeNonnegative} = 0
 end
 properties (Constant)
  Kingdom = 'Animalia'
 end
 properties (Dependent)
  DoubleAge
 end
 properties (Access=private)
  Secret = 7
 end
 events
  Fed
 end
 methods
  function obj = Animal(name, age)
   obj.Name = name; obj.Age = age;
  end
  function y = speak(obj); y = obj.Name; end
  function v = get.DoubleAge(obj); v = obj.Age*2; end
 end
 methods (Static)
  function y = legs(); y = 4; end
 end
end
classdef Dog < Animal
 properties
  Breed = 'mixed'
 end
 methods
  function y = bark(obj); y = 'woof'; end
 end
end
d = Dog('Rex', 3);
"""


def val(src, var="x"):
    return run_source(SRC + src).env[var]


def num(src):
    return float(val(src)[0, 0])


def text(src):
    return val(src)


def cell(src):
    c = val(src)
    return [row[0] for row in c.data]


def expect_error(src):
    try:
        run_source(SRC + src)
    except EvalError:
        return
    raise AssertionError(f"expected EvalError: {src}")


# superclasses: Dog -> Animal -> handle
assert cell("x = superclasses(d);") == ["Animal", "handle"]
assert cell("x = superclasses('Animal');") == ["handle"]
assert cell("x = superclasses(3);") == []
expect_error("x = superclasses('Nope');")

# classInfo summary counts, counted by hand from the declarations:
# props Name Age Kingdom DoubleAge Secret Breed = 6
# methods Animal speak get.DoubleAge legs bark = 5
assert text("i = classInfo(d); x = i.Name;") == "Dog"
assert text("i = classInfo(d); x = i.Superclass;") == "Animal"
assert num("i = classInfo(d); x = i.PropertyCount;") == 6
assert num("i = classInfo(d); x = i.MethodCount;") == 5
assert num("i = classInfo(d); x = i.EventCount;") == 1
assert bool(val("i = classInfo(d); x = i.IsHandle;")[0, 0]) is True
assert bool(val("i = classInfo(d); x = i.IsAbstract;")[0, 0]) is False
assert cell("i = classInfo(d); x = i.EnumMembers;") == []
assert cell("i = classInfo('Dog'); x = i.Superclasses;") == \
    ["Animal", "handle"]

# abstract class reports the unimplemented member
src_abs = ("classdef (Abstract) Shape; methods (Abstract); "
           "y = area(obj); end; end; i = classInfo('Shape'); ")
it = run_source(src_abs + "x = i.IsAbstract;")
assert bool(it.env["x"][0, 0]) is True
it = run_source(src_abs + "x = i.MissingAbstract;")
assert [r[0] for r in it.env["x"].data] == ["area"]

# methodInfo single + table
assert text("t = methodInfo(d, 'speak'); x = t.Origin;") == "Animal"
assert bool(val("t = methodInfo(d, 'speak'); x = t.Inherited;")[0, 0])
assert not bool(val("t = methodInfo(d, 'bark'); x = t.Inherited;")[0, 0])
assert bool(val("t = methodInfo(d, 'legs'); x = t.Static;")[0, 0])
assert bool(val("t = methodInfo(d, 'Animal'); x = t.IsConstructor;")[0, 0])
assert num("t = methodInfo(d, 'Animal'); x = t.NumInputs;") == 2
assert cell("t = methodInfo(d, 'Animal'); x = t.Inputs;") == \
    ["name", "age"]
assert bool(val("t = methodInfo(d, 'get.DoubleAge'); x = t.IsAccessor;")[0, 0])
assert num("t = methodInfo(d); x = numel(t);") == 5
expect_error("t = methodInfo(d, 'fly');")

# propertyInfo: declared type/size/validators/access/flags
assert text("t = propertyInfo(d, 'Age'); x = t.Type;") == "double"
assert val("t = propertyInfo(d, 'Age'); x = t.Size;").tolist() == [[1.0, 1.0]]
assert cell("t = propertyInfo(d, 'Age'); x = t.Validators;") == \
    ["mustBeNonnegative"]
assert text("t = propertyInfo(d, 'Secret'); x = t.Access;") == "private"
assert bool(val("t = propertyInfo(d, 'Kingdom'); x = t.Constant;")[0, 0])
assert bool(val("t = propertyInfo(d, 'DoubleAge'); x = t.Dependent;")[0, 0])
assert bool(val("t = propertyInfo(d, 'Name'); x = t.HasDefault;")[0, 0])
assert text("t = propertyInfo(d, 'Breed'); x = t.Origin;") == "Dog"
assert num("t = propertyInfo(d); x = numel(t);") == 6
expect_error("t = propertyInfo(d, 'Tail');")
expect_error("i = classInfo(3);")
print("phase 617 classdef2: all tests passed")
