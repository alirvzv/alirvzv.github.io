#!/usr/bin/env python3
"""Phase 171 tests: xml2struct / struct2xml (hand-computed)."""
import os
import tempfile

from mr import run_source, EvalError


def val(src, var):
    return run_source(src).env[var]


def expect_error(src):
    try:
        run_source(src)
    except EvalError:
        return
    raise AssertionError(f"expected EvalError: {src}")


# nested struct: root.item(2).price = 20, attribute id='7'
src = ("s = xml2struct('<root><item id=\"7\"><name>a</name>"
       "<price>10</price></item><item id=\"8\"><name>b</name>"
       "<price>20</price></item></root>');")
s = val(src + "x = s.root.item(2).price;", "x")
assert s[0, 0] == 20, s
assert val(src + "n = s.root.item(1).name;", "n") == "a"
assert val(src + "i = s.root.item(1).Attributes.id;", "i") == "7"
# numeric vector text
v = val("s = xml2struct('<r><v>1 2 3</v></r>'); x = s.r.v;", "x")
assert list(v[0]) == [1.0, 2.0, 3.0], v
# round trip through struct2xml
x = val(src + "t = struct2xml(s);", "t")
assert "<price>20</price>" in x and 'id="7"' in x, x
back = val(src + "t = struct2xml(s); s2 = xml2struct(t);"
                 "p = s2.root.item(2).price;", "p")
assert back[0, 0] == 20, back
# struct2xml with explicit root + file write
with tempfile.TemporaryDirectory() as d:
    p = os.path.join(d, "out.xml")
    out = val(f"x = struct2xml(struct('a', 1), 'cfg', '{p}');", "x")
    assert "<a>1</a>" in out and "<cfg>" in out, out
    assert os.path.isfile(p)
    got = val(f"s = xml2struct('{p}'); v = s.cfg.a;", "v")
    assert got[0, 0] == 1, got
# errors
expect_error("s = xml2struct('<root><a></root>');")
expect_error("s = xml2struct('no_such_file_171.xml');")
expect_error("x = struct2xml(42);")
print("phase171 ok")
