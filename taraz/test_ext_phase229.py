#!/usr/bin/env python3
"""Phase 229 tests: jsonpath. Hand-computed."""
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

SRC = ('\'{"store":{"book":['
       '{"title":"A","price":5},{"title":"B","price":15},'
       '{"title":"C","price":25}],"bicycle":{"price":100}}}\'')

# Child + index (0-based).
e = env(f"[v,f]=jsonpath({SRC},'$.store.book[1].title');")
assert e["v"] == "B" and e["f"][0, 0] == 1
# Negative index from the end.
e = env(f"[v,f]=jsonpath({SRC},'$.store.book[-1].price');")
assert e["v"][0, 0] == 25
# Wildcard over the book array, then child: three titles.
e = env(f"[v,f]=jsonpath({SRC},'$.store.book[*].title');")
assert e["f"][0, 0] == 3
assert e["v"].data[0] == ["A", "B", "C"]
# Recursive descent: every price anywhere (3 books + bicycle).
e = env(f"[v,f]=jsonpath({SRC},'$..price');")
assert e["f"][0, 0] == 4
assert sorted(c[0, 0] for c in e["v"].data[0]) == [5, 15, 25, 100]
# Filter: books dearer than 10 -> B and C.
e = env(f"[v,f]=jsonpath({SRC},'$.store.book[?(@.price>10)].title');")
assert e["v"].data[0] == ["B", "C"] and e["f"][0, 0] == 2
# No match: empty value, found 0, not an error.
e = env(f"[v,f]=jsonpath({SRC},'$.store.missing');")
assert e["v"].size == 0 and e["f"][0, 0] == 0
# Struct source instead of JSON text.
e = env("S=struct('a',struct('b',[10 20]));"
        "[v,f]=jsonpath(S,'$.a.b[0]');")
assert e["v"][0, 0] == 10 and e["f"][0, 0] == 1
# Object match becomes a struct; numeric array a row vector.
e = env(f"[v,f]=jsonpath({SRC},'$.store.bicycle');")
assert e["v"].data[0][0]["price"][0, 0] == 100

expect_error("jsonpath('{bad json','$.a');")        # invalid JSON
expect_error(f"jsonpath({SRC},'store.book');")      # path needs $
expect_error(f"jsonpath({SRC},'$.store.book[');")   # unclosed [
expect_error(f"jsonpath({SRC},'$.store..');")       # dangling ..
print("phase229 ok")
