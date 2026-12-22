#!/usr/bin/env python3
"""Phase 620 tests: enumeration reflection/lookup.  Members and
values are hand-read from the declarations (Red=1, Green=2, Blue=4)."""
from mr import run_source, EvalError

SRC = """
classdef Color
 enumeration
  Red(1)
  Green(2)
  Blue(4)
 end
 properties
  v
 end
 methods
  function obj = Color(v); obj.v = v; end
 end
end
classdef Suit
 enumeration
  Spades
  Hearts
 end
end
classdef Plain
 properties
  x = 1
 end
end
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


assert [r[0] for r in val("x = enumNames('Color');").data] == \
    ["Red", "Green", "Blue"]
assert [r[0] for r in val("x = enumNames(Color.Red);").data] == \
    ["Red", "Green", "Blue"]
assert val("x = enumValues('Color');").tolist() == [[1.0], [2.0], [4.0]]
expect_error("x = enumValues('Suit');")   # no numeric property
expect_error("x = enumNames('Plain');")   # no enumeration block
expect_error("x = enumNames('Nope');")

assert bool(val("x = isenum(Color.Red);")[0, 0]) is True
assert bool(val("x = isenum(3);")[0, 0]) is False
assert bool(val("x = isenum(Plain());")[0, 0]) is False
assert val("x = enumMember(Color.Green);") == "Green"
expect_error("x = enumMember(Plain());")

assert num("x = enumOrdinal(Color.Red);") == 1
assert num("x = enumOrdinal(Color.Blue);") == 3
# ordinal of the member array is 1,2,3 (declaration order)
assert val("m = enumeration('Color'); x = enumOrdinal(m);") \
    .tolist() == [[1.0], [2.0], [3.0]]

assert num("m = enumFromName('Color', 'Green'); x = m.v;") == 2
assert val("m = enumFromName('Color', 'Green'); x = enumMember(m);") \
    == "Green"
expect_error("m = enumFromName('Color', 'Pink');")
assert val("m = enumFromOrdinal('Color', 3); x = enumMember(m);") \
    == "Blue"
expect_error("m = enumFromOrdinal('Color', 4);")
expect_error("m = enumFromOrdinal('Color', 0);")
assert val("m = enumFromValue('Color', 4); x = enumMember(m);") == "Blue"
assert val("m = enumFromValue('Color', 1); x = enumMember(m);") == "Red"
expect_error("m = enumFromValue('Color', 3);")
# round trip name -> member -> ordinal -> member
assert val("m = enumFromOrdinal('Color', "
           "enumOrdinal(enumFromName('Color', 'Blue'))); "
           "x = enumMember(m);") == "Blue"

assert num("i = enumInfo('Color'); x = i.Count;") == 3
assert val("i = enumInfo('Color'); x = i.Values;").tolist() == \
    [[1.0], [2.0], [4.0]]
assert bool(val("i = enumInfo('Color'); x = i.HasNumericValues;")[0, 0])
assert not bool(val("i = enumInfo('Suit'); x = i.HasNumericValues;")[0, 0])
assert [r[0] for r in val("i = enumInfo('Suit'); x = i.Members;").data] \
    == ["Spades", "Hearts"]
print("phase 620 enumeration: all tests passed")
