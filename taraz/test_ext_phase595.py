#!/usr/bin/env python3
"""Phase 595 tests: excelio.

Independent checks: unzip the OOXML parts directly, and cross-read
with the core readtable/writetable xlsx support.
"""
import os
import tempfile
import zipfile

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
    p = os.path.join(td, "book.xlsx").replace("\\", "/")
    e = env(
        "sales = table([1; 2; 3], [10.5; 20; 30], "
        "[true; false; true], [\"red\"; \"blue\"; \"red\"], "
        "'VariableNames', {'id', 'amount', 'paid', 'color'}); "
        "calc = {'x', 'y'; 2, 3; '=SUM(A2:B2)', 9}; "
        "sheets = struct('sales', sales, 'calc', {calc}); "
        f"[n, info] = excelio('write', '{p}', sheets);")
    with zipfile.ZipFile(p) as z:
        names = z.namelist()
        assert "xl/worksheets/sheet1.xml" in names
        assert "xl/worksheets/sheet2.xml" in names
        assert "xl/sharedStrings.xml" in names
        sheet2 = z.read("xl/worksheets/sheet2.xml").decode()
        assert "<f>SUM(A2:B2)</f>" in sheet2
        shared = z.read("xl/sharedStrings.xml").decode()
        assert shared.count("<si>") == len(
            {"id", "amount", "paid", "color", "red", "blue",
             "x", "y"})
        sheet1 = z.read("xl/worksheets/sheet1.xml").decode()
        assert "autoFilter" in sheet1 and "frozen" in sheet1

    e = env(f"[names, info] = excelio('sheets', '{p}');")
    assert e["names"].data[0] == ["sales", "calc"]
    dims = e["info"].data[0][0]["sheets"].data[0]
    assert dims[0]["rows"][0, 0] == 4 and dims[0]["cols"][0, 0] == 4

    e = env(f"T = excelio('read', '{p}', 'sales');")
    T = e["T"]
    assert T.names == ["id", "amount", "paid", "color"]
    assert list(T.cols[1].ravel()) == [10.5, 20.0, 30.0]
    assert list(T.cols[2].ravel()) == [True, False, True]
    assert [r[0] for r in T.cols[3].data] == ["red", "blue", "red"]

    # Cell mode keeps the formula text; range selects a block.
    e = env(f"C = excelio('read', '{p}', 2, 'Mode', 'cell');")
    assert e["C"].data[2][0] == "=SUM(A2:B2)"
    assert e["C"].data[1][1][0, 0] == 3.0
    e = env(f"A = excelio('read', '{p}', 'sales', 'Mode', "
            "'matrix', 'Range', 'A2:B3', 'Header', false);")
    assert np.array_equal(e["A"], [[1.0, 10.5], [2.0, 20.0]])

    # Core readtable can read our workbook (first sheet).
    e = env(f"T = readtable('{p}');")
    assert list(e["T"].cols[1].ravel()) == [10.5, 20.0, 30.0]

    # We can read a workbook the core writetable wrote.
    p2 = os.path.join(td, "core.xlsx").replace("\\", "/")
    e = env("T = table([7; 8], [\"u\"; \"v\"], 'VariableNames', "
            f"{{'n', 's'}}); writetable(T, '{p2}'); "
            f"U = excelio('read', '{p2}');")
    assert list(e["U"].cols[0].ravel()) == [7.0, 8.0]
    assert [r[0] for r in e["U"].cols[1].data] == ["u", "v"]

    expect_error(f"T = excelio('read', '{p}', 'nope');")
    expect_error(f"T = excelio('read', '{p}.missing');")

example = mr.BUILTIN_HELP["excelio"].split("مثال: ", 1)[1]
e = env(example)
assert list(e["T"].cols[0].ravel()) == [1.0, 2.0]
print("phase 595 excelio: all tests passed")
