#!/usr/bin/env python3
"""Phase 586 tests: readtable2. Hand-computed expectations."""
import gzip
import math
import os
import tempfile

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


with tempfile.TemporaryDirectory() as td:
    def put(name, text, gz=False):
        p = os.path.join(td, name)
        if gz:
            with gzip.open(p, "wt", encoding="utf-8") as fh:
                fh.write(text)
        else:
            with open(p, "w", encoding="utf-8", newline="") as fh:
                fh.write(text)
        return p.replace("\\", "/")

    # Semicolon sniffing, quoted field holding the delimiter,
    # missing token, logical and string inference.
    p = put("a.csv",
            'name;score;passed;note\n'
            '"ali;reza";10.5;true;ok\n'
            'sara;NA;false;\n'
            'omid;7;yes;fine\n')
    e = env(f"[T, info] = readtable2('{p}');")
    T, info = e["T"], e["info"].data[0][0]
    assert T.names == ["name", "score", "passed", "note"]
    assert T.cols[0].data == [["ali;reza"], ["sara"], ["omid"]]
    assert T.cols[1][0, 0] == 10.5 and math.isnan(T.cols[1][1, 0])
    assert T.cols[1][2, 0] == 7.0
    assert T.cols[2].dtype == bool
    assert list(T.cols[2].ravel()) == [True, False, True]
    assert T.cols[3].data[1][0] is None
    assert info["delimiter"] == ";"
    assert info["types"].data[0] == ["string", "double",
                                     "logical", "string"]
    assert list(info["missingCounts"].ravel()) == [0, 1, 0, 1]
    assert info["nRows"][0, 0] == 3 and info["nCols"][0, 0] == 4

    # European numbers: decimal comma, dot thousands, ';' delimiter.
    p = put("eu.csv", "betrag;anzahl\n1.234,56;3\n-0,5;12\n")
    e = env(f"T = readtable2('{p}', 'DecimalSeparator', ',', "
            "'ThousandsSeparator', '.');")
    assert e["T"].cols[0][0, 0] == 1234.56
    assert e["T"].cols[0][1, 0] == -0.5
    assert list(e["T"].cols[1].ravel()) == [3.0, 12.0]

    # Comments, skipped preamble, datetime column as datenum.
    # datenum(2026,1,15) = ordinal(2026-01-15) + 366 = 740028
    # (datenum(2026,1,1) = 740014 by hand: 730486 for 2000-01-01
    # plus 26*365 + 7 leap days = 9497, plus 13, plus 1 -> check
    # against the core datenum builtin below as reference).
    p = put("log.csv",
            "# exported by instrument\n"
            "preamble junk line\n"
            "day,temp\n"
            "2026-01-15,21.5\n"
            "2026-01-16,22.0\n")
    e = env(f"[T, info] = readtable2('{p}', 'CommentStyle', '#', "
            "'HeaderLines', 2); ref = datenum(2026, 1, 15);")
    assert e["T"].cols[0][0, 0] == e["ref"][0, 0]
    assert e["T"].cols[0][1, 0] == e["ref"][0, 0] + 1
    assert e["info"].data[0][0]["types"].data[0][0] == "datetime"
    assert e["info"].data[0][0]["skippedLines"][0, 0] == 2

    # gzip transparency + tab sniffing + variable subset + range.
    p = put("g.tsv.gz", "a\tb\tc\n1\t2\t3\n4\t5\t6\n7\t8\t9\n",
            gz=True)
    e = env(f"[T, info] = readtable2('{p}', 'Variables', "
            "{'c', 'a'}, 'Range', [2 1 3 3]);")
    assert e["T"].names == ["c", "a"]
    assert list(e["T"].cols[0].ravel()) == [6.0, 9.0]
    assert list(e["T"].cols[1].ravel()) == [4.0, 7.0]
    assert e["info"].data[0][0]["delimiter"] == "\t"

    # Ragged rows pad with missing and are counted; 'error' refuses.
    p = put("rag.csv", "a,b,c\n1,2,3\n4,5\n")
    e = env(f"[T, info] = readtable2('{p}');")
    assert math.isnan(e["T"].cols[2][1, 0])
    assert e["info"].data[0][0]["raggedRows"][0, 0] == 1
    expect_error(f"T = readtable2('{p}', 'Ragged', 'error');")

    # No header: Var1.. and every row is data; whitespace delimiter.
    p = put("ws.txt", "1 2\n3 4\n")
    e = env(f"T = readtable2('{p}', 'ReadVariableNames', false);")
    assert e["T"].names == ["Var1", "Var2"]
    assert np.array_equal(e["T"].cols[1], [[2.0], [4.0]])

    # Duplicate / invalid header names are made valid and unique.
    p = put("dup.csv", "a b,a b,9x\n1,2,3\n")
    e = env(f"T = readtable2('{p}');")
    assert e["T"].names == ["a_b", "a_b_2", "x9x"]

    expect_error("T = readtable2('/nonexistent/nope.csv');")
    expect_error(f"T = readtable2('{p}', 'Bogus', 1);")
    expect_error(f"T = readtable2('{p}', 'Variables', {{'zz'}});")

# The help example must run as written.
example = mr.BUILTIN_HELP["readtable2"].split("مثال: ", 1)[1]
e = env(example)
assert e["T"].names == ["x", "y"]
assert e["T"].cols[0][1, 0] == 3.0
assert math.isnan(e["T"].cols[1][1, 0])
print("phase 586 readtable2: all tests passed")
