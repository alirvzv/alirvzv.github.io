#!/usr/bin/env python3
"""Phase 621 tests: package/namespace introspection, with a real
+pkg folder tree built in a temp directory (hand-known contents)."""
import os
import tempfile

from mr import run_source, EvalError

_root = tempfile.mkdtemp()
os.makedirs(os.path.join(_root, "+ie", "+sub"))
os.makedirs(os.path.join(_root, "+ie", "private"))


def _write(rel, text):
    with open(os.path.join(_root, rel), "w", encoding="utf-8") as fh:
        fh.write(text)


_write("+ie/triple.m", "function y = triple(x)\n y = x * 3;\nend\n")
_write("+ie/Widget.m",
       "classdef Widget\n properties\n  v = 1\n end\n"
       " methods\n  function obj = Widget(v)\n   obj.v = v;\n  end\n"
       " end\nend\n")
_write("+ie/+sub/deep.m", "function y = deep(x)\n y = x * 10;\nend\n")
_write("+ie/private/hidden.m", "function y = hidden()\n y = 1;\nend\n")

PRE = f"addpath('{_root}'); "


def val(src, var="x"):
    return run_source(PRE + src).env[var]


def cell(src):
    return [r[0] for r in val(src).data]


def expect_error(src):
    try:
        run_source(PRE + src)
    except EvalError:
        return
    raise AssertionError(f"expected EvalError: {src}")


# packageList sees the +folders before anything is loaded
pkgs = cell("x = packageList();")
assert "ie" in pkgs and "ie.sub" in pkgs
# and the loaded builtin package after an import
pkgs2 = cell("import matlab.unittest.TestCase; x = packageList();")
assert "matlab.unittest" in pkgs2 and "matlab" in pkgs2

# packageMembers from disk: function, class, subpackage; no private
t = val("t = packageMembers('ie'); x = {t.Name};")
assert sorted(t.data[0]) == ["Widget", "sub", "triple"]
kinds = val("t = packageMembers('ie'); x = {t.Kind};").data[0]
names = val("t = packageMembers('ie'); x = {t.Name};").data[0]
assert dict(zip(names, kinds)) == {"Widget": "class",
                                   "sub": "package",
                                   "triple": "function"}
assert val("t = packageMembers('ie.sub'); x = t.QualifiedName;") == \
    "ie.sub.deep"
expect_error("t = packageMembers('nope');")

# qualifiedName / packageOf on loaded package class and function
assert val("w = ie.Widget(3); x = qualifiedName(w);") == "ie.Widget"
assert val("w = ie.Widget(3); x = packageOf(w);") == "ie"
assert val("import ie.triple; x = qualifiedName('triple');") == "ie.triple"
assert val("import ie.triple; x = packageOf('triple');") == "ie"
assert val("x = packageOf('sqrt');") == ""
assert val("x = packageOf('ie.sub.deep');") == "ie.sub"
assert val("h = @ie.triple; x = qualifiedName(h);") == "ie.triple"
expect_error("x = qualifiedName('nope');")
expect_error("x = qualifiedName(@(x) x);")

# importList: explicit imports and wildcards
assert val("import ie.triple; [t, w] = importList(); x = t.Target;") \
    == "ie.triple"
assert val("import ie.triple; [t, w] = importList(); x = t.Name;") \
    == "triple"
assert cell("import ie.*; [t, w] = importList(); x = w;") == ["ie"]

# resolveName kinds, hand-known
assert val("i = resolveName('sqrt'); x = i.Kind;") == "builtin"
assert val("v = 3; i = resolveName('v'); x = i.Kind;") == "variable"
assert val("function y = myf(x); y = x; end; "
           "i = resolveName('myf'); x = i.Kind;") == "function"
assert val("classdef P; end; i = resolveName('P'); x = i.Kind;") == "class"
assert val("i = resolveName('ie'); x = i.Kind;") == "package"
assert val("import ie.triple; i = resolveName('triple'); x = i.Kind;") \
    == "function"
assert val("import ie.triple; i = resolveName('triple'); "
           "x = i.QualifiedName;") == "ie.triple"
assert val("import ie.triple; i = resolveName('triple'); x = i.Package;") \
    == "ie"
assert val("i = resolveName('definitelyNotAName621'); x = i.Kind;") \
    == "unknown"
# a variable shadows a builtin of the same name
assert val("sqrt = 3; i = resolveName('sqrt'); x = i.Kind;") == "variable"
print("phase 621 package2: all tests passed")
