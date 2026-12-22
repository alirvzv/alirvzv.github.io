#!/usr/bin/env python3
"""Phase 589 tests: jsonencode2. Hand-written JSON expectations,
re-parsed with the standard library as independent reference."""
import json
import math

import numpy as np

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


# Exact compact encoding, key order preserved.
e = env("t = jsonencode2(struct('a', [1 2], 'b', 'x', "
        "'c', true));")
assert e["t"] == '{"a":[1.0,2.0],"b":"x","c":true}'
assert json.loads(e["t"]) == {"a": [1, 2], "b": "x", "c": True}

# SortKeys + Pretty + Indent.
e = env("[t, info] = jsonencode2(struct('b', 1, 'a', 2), "
        "'SortKeys', true, 'Indent', 4);")
assert e["t"] == '{\n    "a": 2.0,\n    "b": 1.0\n}'
assert e["info"].data[0][0]["bytes"][0, 0] == len(e["t"].encode())

# NaN policies.
e = env("t = jsonencode2([1 NaN Inf]);")
assert e["t"] == "[1.0,null,null]"
e = env("t = jsonencode2([NaN -Inf], 'NaNPolicy', 'string');")
assert e["t"] == '["NaN","-Inf"]'
expect_error("t = jsonencode2(NaN, 'NaNPolicy', 'error');")

# Complex round trip through the tagged object.
e = env("t = jsonencode2(3 + 4i); z = jsonencode2('decode', t);")
assert json.loads(e["t"]) == {"__complex__": [3.0, 4.0]}
assert e["z"][0, 0] == 3 + 4j
expect_error("t = jsonencode2(1i, 'ComplexPolicy', 'error');")

# Table -> records with true types.
e = env("T = table([1; 2], [\"a\"; \"b\"], 'VariableNames', "
        "{'id', 's'}); t = jsonencode2(T);")
assert json.loads(e["t"]) == [{"id": 1.0, "s": "a"},
                              {"id": 2.0, "s": "b"}]

# Decode shapes: matrix, struct array, mixed cell, null in array.
e = env("A = jsonencode2('decode', '[[1,2],[3,null]]');")
assert e["A"][0, 1] == 2.0 and math.isnan(e["A"][1, 1])
e = env("S = jsonencode2('decode', "
        "'[{\"id\":1,\"s\":\"a\"},{\"id\":2,\"s\":\"b\"}]');")
assert e["S"].shape == (1, 2)
assert e["S"].data[0][1]["s"] == "b"
e = env("C = jsonencode2('decode', '[1, \"x\", true]');")
assert e["C"].data[0][0][0, 0] == 1.0
assert e["C"].data[0][1] == "x"
assert bool(e["C"].data[0][2][0, 0]) is True

# Strictness: duplicate keys, NaN literal, trailing garbage.
expect_error("S = jsonencode2('decode', '{\"a\":1,\"a\":2}');")
e = env("S = jsonencode2('decode', '{\"a\":1,\"a\":2}', "
        "'DuplicateKeys', 'last');")
assert e["S"].data[0][0]["a"][0, 0] == 2.0
expect_error("S = jsonencode2('decode', '{\"a\": NaN}');")
expect_error("S = jsonencode2('decode', '[1,2] extra');")

# Big integers: 2^53 + 1 cannot be a double exactly.
big = str(2 ** 53 + 1)
e = env(f"[S, info] = jsonencode2('decode', '{{\"n\": {big}}}', "
        "'BigInt', 'string');")
assert e["S"].data[0][0]["n"] == big
assert e["info"].data[0][0]["bigInts"][0, 0] == 1
expect_error(f"S = jsonencode2('decode', '{{\"n\": {big}}}', "
             "'BigInt', 'error');")

# Renamed keys are reported, not silent.
e = env("[S, info] = jsonencode2('decode', "
        "'{\"first name\": 1, \"9lives\": 2}');")
assert e["S"].fields == ["first_name", "x9lives"]
renamed = e["info"].data[0][0]["renamedKeys"].data[0]
assert len(renamed) == 2

# NDJSON both ways.
e = env("S = struct('id', {1, 2}, 'v', {10, 20}); "
        "t = jsonencode2('ndjson', S); "
        "U = jsonencode2('ndjsondecode', t);")
lines = e["t"].splitlines()
assert [json.loads(ln)["v"] for ln in lines] == [10.0, 20.0]
assert e["U"].shape == (1, 2)
assert e["U"].data[0][1]["v"][0, 0] == 20.0

# Validate mode.
e = env("[ok, info] = jsonencode2('validate', "
        "'{\"a\": [1, {\"b\": 2}]}');")
assert bool(e["ok"][0, 0]) is True
assert e["info"].data[0][0]["depth"][0, 0] == 3
expect_error("ok = jsonencode2('validate', '{bad}');")

# ND numeric array encodes nested and decodes to a cell of matrices.
e = env("A = zeros(2, 2, 2); A(1, 1, 2) = 5; "
        "t = jsonencode2(A);")
assert json.loads(e["t"]) == [[[0.0, 5.0], [0.0, 0.0]],
                              [[0.0, 0.0], [0.0, 0.0]]]

example = mr.BUILTIN_HELP["jsonencode2"].split("مثال: ", 1)[1]
e = env(example)
assert e["S"].data[0][0]["b"] == "x"
print("phase 589 jsonencode2: all tests passed")
