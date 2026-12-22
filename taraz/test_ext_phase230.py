#!/usr/bin/env python3
"""Phase 230 tests: csvsummary. Hand-computed."""
import os
import tempfile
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

with tempfile.TemporaryDirectory() as td:
    path = os.path.join(td, "data.csv").replace("\\", "/")
    with open(path, "w", encoding="utf-8") as fh:
        fh.write("a,b,name\n1,10,x\n2,,y\n3,30,x\n4,40,z\n")
    e = env(f"[tbl,info]=csvsummary('{path}');")
    tbl = e["tbl"]
    assert tbl.shape == (2, 10), tbl
    # Column a = 1,2,3,4: mean 2.5, sample std sqrt(5/3),
    # quartiles by linear interpolation 1.75 / 2.5 / 3.25.
    assert np.allclose(tbl[0], [1, 4, 0, 2.5, np.sqrt(5/3),
                                1, 1.75, 2.5, 3.25, 4]), tbl[0]
    # Column b = 10,missing,30,40: mean 80/3, var 700/3,
    # quartiles 20 / 30 / 35.
    assert np.allclose(tbl[1], [2, 3, 1, 80/3, np.sqrt(700/3),
                                10, 20, 30, 35, 40]), tbl[1]
    d = e["info"].data[0][0]
    assert d["names"].data[0] == ["a", "b", "name"]
    assert d["nRows"][0, 0] == 4 and d["nCols"][0, 0] == 3
    assert np.allclose(d["numericCols"], [[1, 2]])
    assert np.allclose(d["textCols"], [[3]])

    # Semicolon delimiter and quoted field with a comma inside.
    semi = os.path.join(td, "semi.csv").replace("\\", "/")
    with open(semi, "w", encoding="utf-8") as fh:
        fh.write('x;label\n5;"a,b"\n7;"c"\n')
    e = env(f"[tbl,info]=csvsummary('{semi}','Delimiter',';');")
    assert np.allclose(e["tbl"][0, :4], [1, 2, 0, 6])
    assert np.allclose(e["info"].data[0][0]["textCols"], [[2]])

    # Ragged file and text-only file are errors.
    rag = os.path.join(td, "rag.csv").replace("\\", "/")
    with open(rag, "w", encoding="utf-8") as fh:
        fh.write("a,b\n1,2\n3\n")
    expect_error(f"csvsummary('{rag}');")
    txt = os.path.join(td, "txt.csv").replace("\\", "/")
    with open(txt, "w", encoding="utf-8") as fh:
        fh.write("a,b\nx,y\n")
    expect_error(f"csvsummary('{txt}');")

expect_error("csvsummary('no_such_file_zzz.csv');")
print("phase230 ok")
