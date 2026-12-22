#!/usr/bin/env python3
"""Phase 362 tests: gzip/gunzip round-trip in a temp dir."""
import os
import tempfile

from mr import run_source, EvalError


def expect_error(src):
    try:
        run_source(src)
    except EvalError:
        return
    raise AssertionError(f"expected EvalError: {src}")

with tempfile.TemporaryDirectory() as d:
    src = os.path.join(d, "data.txt")
    payload = ("تراز " * 500 + "12345\n").encode("utf-8")
    with open(src, "wb") as f:
        f.write(payload)
    out = run_source(f"x = gzip('{src}');").env["x"]
    assert out == src + ".gz" and os.path.isfile(out)
    with open(out, "rb") as f:
        magic = f.read(2)
    assert magic == b"\x1f\x8b"  # gzip magic number
    assert os.path.getsize(out) < len(payload)  # repetitive -> smaller
    back = os.path.join(d, "back.txt")
    out2 = run_source(f"x = gunzip('{out}', '{back}');").env["x"]
    assert out2 == back
    with open(back, "rb") as f:
        assert f.read() == payload
    # default output name strips .gz (overwrites original with same bytes)
    run_source(f"gunzip('{out}');")
    with open(src, "rb") as f:
        assert f.read() == payload
    expect_error(f"gzip('{d}/nope.txt');")
    expect_error(f"gunzip('{src}');")            # no .gz suffix
    bad = os.path.join(d, "bad.gz")
    with open(bad, "wb") as f:
        f.write(b"not gzip at all")
    expect_error(f"gunzip('{bad}');")
    expect_error(f"gzip('{src}', '{src}');")
print("phase 362 gzip/gunzip: all tests passed")
