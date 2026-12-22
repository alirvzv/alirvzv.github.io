#!/usr/bin/env python3
"""Phase 594 tests: matfile (MATLAB Level-5, version 7).

Independent reference: scipy.io.savemat/loadmat both directions.
"""
import os
import tempfile

import numpy as np
import scipy.io
import scipy.sparse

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
    p = os.path.join(td, "t.mat").replace("\\", "/")
    e = env("S = struct('A', [1 2; 3 4], 'z', 3 + 4i, "
            "'name', 'taraz', 'flag', [true false], "
            "'inner', struct('x', 10, 'y', [5 6]), "
            "'cells', {{1, 'two'; [3 4], true}}); "
            f"[n, info] = matfile('write', '{p}', S);")
    with open(p, "rb") as fh:
        blob = fh.read()
    assert blob[:6] == b"MATLAB"
    assert blob[126:128] == b"IM"
    assert e["n"][0, 0] == len(blob)

    # scipy reads what we wrote.
    ref = scipy.io.loadmat(p)
    assert np.array_equal(ref["A"], [[1, 2], [3, 4]])
    assert ref["z"][0, 0] == 3 + 4j
    assert ref["name"][0] == "taraz"
    assert list(ref["flag"].ravel()) == [1, 0]
    assert ref["inner"][0, 0]["x"][0, 0] == 10
    assert ref["cells"][0, 1][0] == "two"
    assert np.array_equal(ref["cells"][1, 0], [[3, 4]])

    # We read it back.
    e = env(f"[T, info] = matfile('read', '{p}');")
    t = e["T"].data[0][0]
    assert np.array_equal(t["A"], [[1, 2], [3, 4]])
    assert t["z"][0, 0] == 3 + 4j
    assert t["name"] == "taraz"
    assert list(t["flag"].ravel()) == [True, False]
    assert t["inner"].data[0][0]["y"].ravel().tolist() == [5, 6]
    assert t["cells"].data[1][0].ravel().tolist() == [3, 4]
    names = [r["name"] for r in
             e["info"].data[0][0]["variables"].data[0]]
    assert names == ["A", "z", "name", "flag", "inner", "cells"]

    # Selective read + info mode.
    e = env(f"T = matfile('read', '{p}', 'A'); "
            f"info = matfile('info', '{p}');")
    assert e["T"].fields == ["A"]
    expect_error(f"T = matfile('read', '{p}', 'nope');")

    # scipy writes (compressed v7 and uncompressed), we read,
    # including sparse and integer classes.
    for compress in (True, False):
        p2 = os.path.join(td, f"s{compress}.mat")
        scipy.io.savemat(p2, {
            "M": np.array([[1.5, 2.5], [3.5, 4.5]]),
            "ints": np.array([[1, -2]], dtype=np.int32),
            "sp": scipy.sparse.csc_matrix(
                np.array([[0.0, 5.0], [6.0, 0.0]])),
            "txt": "hello",
        }, do_compression=compress)
        e = env(f"T = matfile('read', "
                f"'{p2.replace(chr(92), '/')}');")
        t = e["T"].data[0][0]
        assert np.array_equal(t["M"], [[1.5, 2.5], [3.5, 4.5]])
        assert list(t["ints"].ravel()) == [1.0, -2.0]
        assert np.array_equal(t["sp"], [[0, 5], [6, 0]])
        assert t["txt"] == "hello"

    expect_error(f"T = matfile('read', '{p}.missing');")
    bad = os.path.join(td, "bad.mat").replace("\\", "/")
    with open(bad, "wb") as fh:
        fh.write(b"not a mat file at all, just text........")
    expect_error(f"T = matfile('read', '{bad}');")

example = mr.BUILTIN_HELP["matfile"].split("مثال: ", 1)[1]
e = env(example)
assert e["T"].data[0][0]["A"][1, 1] == 4.0
print("phase 594 matfile: all tests passed")
