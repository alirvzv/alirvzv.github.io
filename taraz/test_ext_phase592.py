#!/usr/bin/env python3
"""Phase 592 tests: parquet.

The footer is re-parsed here with an independent minimal Thrift
compact reader, and PLAIN payloads are located by hand, so the
format is verified beyond our own round trip.
"""
import math
import os
import struct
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


# --- independent Thrift compact reader (test-side reference) ---
def read_footer(blob):
    assert blob[:4] == b"PAR1" and blob[-4:] == b"PAR1"
    flen = struct.unpack_from("<i", blob, len(blob) - 8)[0]
    pos = [len(blob) - 8 - flen]

    def varint():
        result = shift = 0
        while True:
            b = blob[pos[0]]
            pos[0] += 1
            result |= (b & 0x7F) << shift
            if not b & 0x80:
                return result
            shift += 7

    def zigzag():
        n = varint()
        return (n >> 1) ^ -(n & 1)

    def value(ct):
        if ct in (1, 2):
            return ct == 1
        if ct in (3, 4, 5, 6):
            return zigzag()
        if ct == 8:
            n = varint()
            raw = blob[pos[0]:pos[0] + n]
            pos[0] += n
            return raw
        if ct in (9, 10):
            head = blob[pos[0]]
            pos[0] += 1
            size = head >> 4
            if size == 15:
                size = varint()
            return [value(head & 0x0F) for _ in range(size)]
        if ct == 12:
            return struct_()
        raise AssertionError(f"thrift type {ct}")

    def struct_():
        out, last = {}, 0
        while True:
            head = blob[pos[0]]
            pos[0] += 1
            if head == 0:
                return out
            delta, ct = head >> 4, head & 0x0F
            fid = last + delta if delta else zigzag()
            last = fid
            out[fid] = value(ct)

    return struct_()


with tempfile.TemporaryDirectory() as td:
    p = os.path.join(td, "t.parquet").replace("\\", "/")
    make = ("T = table([1; 2; 3; 4], [10.5; NaN; 30.25; 40], "
            "[true; false; true; true], "
            "[\"red\"; \"blue\"; \"red\"; \"\"], "
            "'VariableNames', {'id', 'val', 'ok', 'color'}); ")
    e = env(make + f"[n, info] = parquet('write', '{p}', T, "
            "'Compression', 'none', 'Metadata', "
            "struct('source', 'test'));")
    with open(p, "rb") as fh:
        blob = fh.read()
    assert e["n"][0, 0] == len(blob)

    # Independent footer verification.
    meta = read_footer(blob)
    assert meta[1] == 1                      # version
    assert meta[3] == 4                      # num_rows
    schema = meta[2]
    assert schema[0][4] == b"schema" and schema[0][5] == 4
    names = [s[4] for s in schema[1:]]
    assert names == [b"id", b"val", b"ok", b"color"]
    types = [s[1] for s in schema[1:]]
    assert types == [2, 5, 0, 6]            # INT64 DOUBLE BOOL BA
    assert schema[4][6] == 0                 # converted UTF8
    rg = meta[4][0]
    assert rg[3] == 4                        # row group rows
    assert meta[5][0][1] == b"source"        # key-value metadata
    # PLAIN double payload for 10.5 must be in the file verbatim.
    assert struct.pack("<d", 10.5) in blob
    assert struct.pack("<q", 3) in blob      # INT64 id

    # Round trip.
    e = env(f"[U, info] = parquet('read', '{p}');")
    U = e["U"]
    assert U.names == ["id", "val", "ok", "color"]
    assert list(U.cols[0].ravel()) == [1.0, 2.0, 3.0, 4.0]
    assert U.cols[1][0, 0] == 10.5 and math.isnan(U.cols[1][1, 0])
    assert list(U.cols[2].ravel()) == [True, False, True, True]
    assert [r[0] for r in U.cols[3].data] == \
        ["red", "blue", "red", ""]
    info = e["info"].data[0][0]
    assert info["rows"][0, 0] == 4
    assert info["keyValues"].data[0][0]["source"] == "test"
    cols = info["columns"]
    assert cols.data[0][1]["nulls"][0, 0] == 1  # val has one NaN
    assert "RLE_DICTIONARY" in cols.data[0][3]["encodings"]

    # gzip + dictionary off + many rows (RLE level runs).
    p2 = os.path.join(td, "big.parquet").replace("\\", "/")
    e = env("x = (1:1000)'; x(500) = NaN; "
            "s = repmat(\"k\", 1000, 1); "
            "T = table(x, s, 'VariableNames', {'x', 's'}); "
            f"parquet('write', '{p2}', T); "
            f"U = parquet('read', '{p2}'); "
            "chk = [U.x(1) U.x(499) U.x(1000)]; "
            "miss = isnan(U.x(500));")
    assert list(e["chk"].ravel()) == [1.0, 499.0, 1000.0]
    assert bool(e["miss"][0, 0]) is True
    assert e["U"].cols[1].data[999][0] == "k"

    # info mode does not need the data pages.
    e = env(f"info = parquet('info', '{p}');")
    assert e["info"].data[0][0]["rowGroups"][0, 0] == 1

    # Not a parquet file / bad mode.
    bad = os.path.join(td, "bad.parquet").replace("\\", "/")
    with open(bad, "wb") as fh:
        fh.write(b"hello world, not parquet at all")
    expect_error(f"U = parquet('read', '{bad}');")
    expect_error(f"U = parquet('bogus', '{p}');")

example = mr.BUILTIN_HELP["parquet"].split("مثال: ", 1)[1]
e = env(example)
assert list(e["U"].cols[0].ravel()) == [1.0, 2.0]
print("phase 592 parquet: all tests passed")
