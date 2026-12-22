#!/usr/bin/env python3
"""Phase 587 tests: writetable2 (core writetable already exists).

Expected file contents are hand-written; JSON is re-parsed with the
standard library as an independent reference.
"""
import gzip
import json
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


assert "writetable" in mr.BUILTINS  # hence the stronger writetable2

with tempfile.TemporaryDirectory() as td:
    def path(name):
        return os.path.join(td, name).replace("\\", "/")

    make = ("T = table([1; 2; 3], [10.5; NaN; 30], "
            "[true; false; true], [\"a,b\"; \"c\"; \"d\"], "
            "'VariableNames', {'id', 'val', 'ok', 'tag'}); ")

    # Exact CSV bytes: quoting only where needed, NaN -> empty.
    p = path("o.csv")
    e = env(make + f"[n, info] = writetable2(T, '{p}', "
            "'FloatFormat', '%.6g');")
    with open(p, encoding="utf-8") as fh:
        text = fh.read()
    assert text == ('id,val,ok,tag\n'
                    '1,10.5,true,"a,b"\n'
                    '2,,false,c\n'
                    '3,30,true,d\n'), repr(text)
    assert e["n"][0, 0] == len(text.encode())
    assert e["info"].data[0][0]["format"] == "csv"
    assert e["info"].data[0][0]["nCols"][0, 0] == 4

    # JSON keeps types: numbers numeric, bool boolean, NaN null.
    p = path("o.json")
    env(make + f"writetable2(T, '{p}');")
    with open(p, encoding="utf-8") as fh:
        records = json.load(fh)
    assert records == [
        {"id": 1.0, "val": 10.5, "ok": True, "tag": "a,b"},
        {"id": 2.0, "val": None, "ok": False, "tag": "c"},
        {"id": 3.0, "val": 30.0, "ok": True, "tag": "d"}]

    # NDJSON: one object per line.
    p = path("o.ndjson")
    env(make + f"writetable2(T, '{p}');")
    with open(p, encoding="utf-8") as fh:
        lines = fh.read().splitlines()
    assert len(lines) == 3
    assert json.loads(lines[1])["val"] is None

    # Markdown with pipe escaping.
    p = path("o.md")
    env("T = table([1; 2], [\"x|y\"; \"z\"], 'VariableNames', "
        f"{{'a', 'b'}}); writetable2(T, '{p}');")
    with open(p, encoding="utf-8") as fh:
        assert fh.read() == ("| a | b |\n| --- | --- |\n"
                             "| 1 | x\\|y |\n| 2 | z |\n")

    # Append + CRLF + custom missing token + no header.
    p = path("app.csv")
    env(make + f"writetable2(T, '{p}', 'MissingToken', 'NA', "
        "'LineEnding', 'crlf');")
    env(make + f"writetable2(T, '{p}', 'Append', true, "
        "'WriteVariableNames', false, 'MissingToken', 'NA', "
        "'LineEnding', 'crlf');")
    with open(p, "rb") as fh:
        raw = fh.read().decode()
    assert raw.count("\r\n") == 7  # header+3 rows, then 3 rows
    assert ",NA," in raw

    # Multi-column variable expands; gzip round-trips via readtable2.
    p = path("m.csv.gz")
    env("T = table([1 2; 3 4], [5; 6], 'VariableNames', "
        f"{{'pair', 'z'}}); writetable2(T, '{p}');")
    with gzip.open(p, "rt", encoding="utf-8") as fh:
        assert fh.read().splitlines()[0] == "pair_1,pair_2,z"
    e = env(f"U = readtable2('{p}');")
    assert e["U"].names == ["pair_1", "pair_2", "z"]
    assert list(e["U"].cols[1].ravel()) == [2.0, 4.0]

    expect_error(make + "writetable2(T, 'x.csv', 'Format', 'yaml');")
    expect_error("writetable2([1 2], 'x.csv');")
    expect_error(make + f"writetable2(T, '{path('no/dir/o.csv')}');")

example = mr.BUILTIN_HELP["writetable2"].split("مثال: ", 1)[1]
e = env(example)
assert e["n"][0, 0] > 0
print("phase 587 writetable2: all tests passed")
