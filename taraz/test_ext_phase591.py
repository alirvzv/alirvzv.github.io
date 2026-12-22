#!/usr/bin/env python3
"""Phase 591 tests: yaml2. Hand-computed YAML spec examples."""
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


def decode(text):
    esc = text.replace("%", "%%").replace("\\", "\\\\") \
        .replace("'", "''").replace("\n", "\\n") \
        .replace("\t", "\\t")
    return env(f"[S, info] = yaml2('decode', sprintf('{esc}'));")


# Anchors, aliases and merge keys.
e = decode("defaults: &def\n"
           "  retries: 3\n"
           "  timeout: 30\n"
           "prod:\n"
           "  <<: *def\n"
           "  timeout: 60\n"
           "copy: *def\n")
s = e["S"].data[0][0]
assert s["prod"].data[0][0]["retries"][0, 0] == 3.0
assert s["prod"].data[0][0]["timeout"][0, 0] == 60.0  # explicit wins
assert s["copy"].data[0][0]["timeout"][0, 0] == 30.0
assert e["info"].data[0][0]["anchors"][0, 0] == 1

# Block scalars: literal clip, literal strip, folded.
e = decode("lit: |\n"
           "  line one\n"
           "  line two\n"
           "strip: |-\n"
           "  no newline\n"
           "fold: >\n"
           "  folded text\n"
           "  continues here\n"
           "\n"
           "  new paragraph\n")
s = e["S"].data[0][0]
assert s["lit"] == "line one\nline two\n"
assert s["strip"] == "no newline"
assert s["fold"] == "folded text continues here\nnew paragraph\n"

# Typed scalars: hex, octal, inf, 1.1 booleans, tags, timestamp.
e = decode("hex: 0xFF\n"
           "oct: 0o17\n"
           "inf: .inf\n"
           "yesv: yes\n"
           "offv: off\n"
           "astext: !!str 42\n"
           "day: 2026-01-15\n"
           "nothing: ~\n")
s = e["S"].data[0][0]
assert s["hex"][0, 0] == 255.0 and s["oct"][0, 0] == 15.0
assert s["inf"][0, 0] == float("inf")
assert bool(s["yesv"][0, 0]) is True
assert bool(s["offv"][0, 0]) is False
assert s["astext"] == "42"
ref = env("x = datenum(2026, 1, 15);")["x"][0, 0]
assert s["day"][0, 0] == ref
assert s["nothing"].size == 0

# Sequences of mappings, flow collections, nested sequence indent.
e = decode("users:\n"
           "  - id: 1\n"
           "    role: admin\n"
           "  - id: 2\n"
           "    role: guest\n"
           "point: {x: 1, y: [2, 3]}\n"
           "tags:\n"
           "- alpha\n"
           "- beta\n")
s = e["S"].data[0][0]
assert s["users"].shape == (1, 2)
assert s["users"].data[0][1]["role"] == "guest"
assert list(s["point"].data[0][0]["y"].ravel()) == [2.0, 3.0]
assert s["tags"].data[0] == ["alpha", "beta"]

# Multi-document stream -> cell.
e = decode("---\na: 1\n---\nb: 2\n")
assert e["info"].data[0][0]["documents"][0, 0] == 2
assert e["S"].data[0][0].data[0][0]["a"][0, 0] == 1.0
assert e["S"].data[0][1].data[0][0]["b"][0, 0] == 2.0

# Quoted scalars and plain multiline folding.
e = decode("single: 'it''s'\n"
           "double: \"a\\tb\"\n"
           "plain: a long\n"
           "  folded value\n")
s = e["S"].data[0][0]
assert s["single"] == "it's"
assert s["double"] == "a\tb"
assert s["plain"] == "a long folded value"

# Errors: duplicate key, unknown anchor, custom tag, tabs.
expect_error("S = yaml2('decode', sprintf('a: 1\\na: 2\\n'));")
expect_error("S = yaml2('decode', 'a: *missing');")
expect_error("S = yaml2('decode', 'a: !custom 1');")

# Encode: quoting only when needed; round trip preserves values.
e = env("S = struct('name', 'yes', 'n', 42, 'ratio', 0.5, "
        "'items', [1 2], 'note', 'plain text'); "
        "t = yaml2('encode', S); U = yaml2('decode', t);")
assert '"yes"' in e["t"]          # would re-read as boolean
assert "note: plain text" in e["t"]
u = e["U"].data[0][0]
assert u["name"] == "yes" and u["n"][0, 0] == 42.0
assert list(u["items"].ravel()) == [1.0, 2.0]

# Write/read through a file.
with tempfile.TemporaryDirectory() as td:
    p = os.path.join(td, "c.yml").replace("\\", "/")
    e = env("S = struct('a', 1, 'b', struct('c', [1 2 3])); "
            f"n = yaml2('write', '{p}', S); "
            f"T = yaml2('read', '{p}');")
    assert e["n"][0, 0] == os.path.getsize(p)
    assert list(e["T"].data[0][0]["b"].data[0][0]["c"]
                .ravel()) == [1.0, 2.0, 3.0]

example = mr.BUILTIN_HELP["yaml2"].split("مثال: ", 1)[1]
e = env(example)
assert e["S"].data[0][0]["b"][0, 0] == 1.0
print("phase 591 yaml2: all tests passed")
