#!/usr/bin/env python3
"""Phase 590 tests: xmlread2. Hand-computed expectations."""
import os
import tempfile

import mr
from mr import run_source, EvalError


def env(src):
    return run_source(src).env


def expect_error(src):
    try:
        run_source(src)
    except EvalError:
        return
    raise AssertionError(f"expected EvalError: {src}")


XML = """<?xml version="1.0" encoding="UTF-8"?>
<!-- catalog export -->
<catalog xmlns="urn:taraz:cat" count="2">
  <book id="b1" lang="fa">
    <title>Algebra</title>
    <price>12.5</price>
    <tag>math</tag>
    <tag>school</tag>
  </book>
  <book id="b2" lang="en">
    <title>Geometry</title>
    <price>9</price>
    <tag>math</tag>
  </book>
  <matrix>1 2; 3 4</matrix>
  <flag>true</flag>
</catalog>
"""

with tempfile.TemporaryDirectory() as td:
    p = os.path.join(td, "cat.xml").replace("\\", "/")
    with open(p, "w", encoding="utf-8") as fh:
        fh.write(XML)

    e = env(f"[S, info] = xmlread2('{p}');")
    cat = e["S"].data[0][0]["catalog"].data[0][0]
    assert cat["count"][0, 0] == 2.0
    books = cat["book"]
    assert books.shape == (1, 2)  # repeated children group
    b1 = books.data[0][0]
    assert b1["id"] == "b1" and b1["title"] == "Algebra"
    assert b1["price"][0, 0] == 12.5
    assert b1["tag"].data[0] == ["math", "school"]
    assert cat["matrix"].tolist() == [[1.0, 2.0], [3.0, 4.0]]
    assert bool(cat["flag"][0, 0]) is True
    info = e["info"].data[0][0]
    assert info["root"] == "catalog"
    assert info["namespaces"].data[0] == ["urn:taraz:cat"]
    assert info["comments"][0, 0] == 1
    assert info["depth"][0, 0] == 3

    # DOM mode keeps the namespace URI.
    e = env(f"D = xmlread2('{p}', 'Mode', 'dom');")
    d = e["D"].data[0][0]
    assert d["Name"] == "catalog"
    assert d["Namespace"] == "urn:taraz:cat"
    assert d["Attributes"].data[0][0]["count"] == "2"
    assert len(d["Children"].data[0]) == 4

    # XPath: predicate, position, descendant, attribute, text.
    e = env(f"[V, info] = xmlread2('{p}', 'XPath', "
            "'/catalog/book[@id=''b2'']/price');")
    assert e["V"][0, 0] == 9.0
    assert e["info"].data[0][0]["matches"][0, 0] == 1
    e = env(f"V = xmlread2('{p}', 'XPath', '/catalog/book[1]/title');")
    assert e["V"] == "Algebra"
    e = env(f"V = xmlread2('{p}', 'XPath', '//tag');")
    assert e["V"].data[0] == ["math", "school", "math"]
    e = env(f"V = xmlread2('{p}', 'XPath', '/catalog/book/@lang');")
    assert e["V"].data[0] == ["fa", "en"]
    e = env(f"V = xmlread2('{p}', 'XPath', "
            "'/catalog/book[2]/title/text()');")
    assert e["V"] == "Geometry"
    e = env(f"[V, info] = xmlread2('{p}', 'XPath', "
            "'/catalog/missing');")
    assert e["V"].size == 0
    assert e["info"].data[0][0]["matches"][0, 0] == 0

    # Mixed content keeps text beside children; CDATA is text.
    e = env("S = xmlread2('<p>Hello <b>bold</b> world</p>');")
    pdata = e["S"].data[0][0]["p"].data[0][0]
    assert pdata["b"] == "bold"
    assert pdata["Text"] == "Hello world"
    e = env("S = xmlread2('<a><![CDATA[x < y]]></a>');")
    assert e["S"] == "x < y"  # bare-scalar root is not wrapped

    # XXE and malformed XML are refused.
    expect_error("S = xmlread2('<!DOCTYPE r [<!ENTITY x \"y\">]>"
                 "<r>&x;</r>');")
    expect_error("S = xmlread2('<a><b></a>');")
    expect_error(f"V = xmlread2('{p}', 'XPath', '/catalog/book["
                 "price>1]');")

example = mr.BUILTIN_HELP["xmlread2"].split("مثال: ", 1)[1]
e = env(example)
assert e["S"].data[0][0]["id"][0, 0] == 2.0
print("phase 590 xmlread2: all tests passed")
