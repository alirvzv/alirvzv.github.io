#!/usr/bin/env python3
"""Phase 588 tests: readmatrix2 (core readmatrix already exists).

References: hand-computed matrices, numpy's own .npy writer, and
struct-packed raw bytes.
"""
import math
import os
import struct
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


assert "readmatrix" in mr.BUILTINS  # hence readmatrix2

with tempfile.TemporaryDirectory() as td:
    def put(name, data):
        p = os.path.join(td, name)
        mode = "wb" if isinstance(data, bytes) else "w"
        with open(p, mode) as fh:
            fh.write(data)
        return p.replace("\\", "/")

    # Comments + header line auto-skipped, D exponents, missing.
    p = put("m.txt", "% instrument export\n"
                     "# second comment\n"
                     "time  volts  amps\n"
                     "0  1.0D+01  NA\n"
                     "1  2.5      -3\n")
    e = env(f"[A, info] = readmatrix2('{p}');")
    A = e["A"]
    assert A.shape == (2, 3)
    assert A[0, 1] == 10.0 and math.isnan(A[0, 2])
    assert A[1, 2] == -3.0
    info = e["info"].data[0][0]
    assert info["skippedLines"][0, 0] == 3
    assert info["missingCount"][0, 0] == 1
    assert info["format"] == "text"

    # Complex entries.
    p = put("c.txt", "1+2i 3-4j\n-5i 6\n")
    e = env(f"[A, info] = readmatrix2('{p}');")
    assert e["A"][0, 0] == 1 + 2j and e["A"][0, 1] == 3 - 4j
    assert e["A"][1, 0] == -5j and e["A"][1, 1] == 6
    assert bool(e["info"].data[0][0]["isComplex"][0, 0]) is True

    # European decimal commas with semicolons.
    p = put("eu.txt", "1,5;2,25\n3;4,5\n")
    e = env(f"A = readmatrix2('{p}', 'DecimalSeparator', ',');")
    assert np.array_equal(e["A"], [[1.5, 2.25], [3.0, 4.5]])

    # Range submatrix (1-based, inclusive).
    p = put("r.txt", "1 2 3\n4 5 6\n7 8 9\n")
    e = env(f"A = readmatrix2('{p}', 'Range', [2 2 3 3]);")
    assert np.array_equal(e["A"], [[5.0, 6.0], [8.0, 9.0]])

    # JSON matrix with null.
    p = put("j.json", "[[1, null], [3, 4]]")
    e = env(f"A = readmatrix2('{p}');")
    assert e["A"][0, 0] == 1.0 and math.isnan(e["A"][0, 1])

    # .npy written by numpy itself, Fortran order int32.
    p = os.path.join(td, "a.npy")
    np.save(p, np.asfortranarray(
        np.array([[1, 2, 3], [4, 5, 6]], dtype=np.int32)))
    e = env(f"[A, info] = readmatrix2('{p.replace(chr(92), '/')}');")
    assert np.array_equal(e["A"], [[1, 2, 3], [4, 5, 6]])
    assert e["info"].data[0][0]["format"] == "npy"

    # Raw big-endian int16, column-major: bytes for [1 3; 2 4].
    p = put("raw.bin", struct.pack(">4h", 1, 2, 3, 4))
    e = env(f"A = readmatrix2('{p}', 'Format', 'int16', "
            "'Dimensions', [2 2], 'ByteOrder', 'big');")
    assert np.array_equal(e["A"], [[1.0, 3.0], [2.0, 4.0]])

    # Ragged and non-numeric-after-data are errors, not silence.
    p = put("bad.txt", "1 2 3\n4 5\n")
    expect_error(f"A = readmatrix2('{p}');")
    p = put("bad2.txt", "1 2\nx y\n")
    expect_error(f"A = readmatrix2('{p}');")
    expect_error("A = readmatrix2('/nonexistent/x.txt');")

example = mr.BUILTIN_HELP["readmatrix2"].split("مثال: ", 1)[1]
e = env(example)
assert np.array_equal(e["A"], [[1.0, 2.0], [3.0, 4.0]])
print("phase 588 readmatrix2: all tests passed")
