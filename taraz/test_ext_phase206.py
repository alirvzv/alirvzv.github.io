#!/usr/bin/env python3
"""Phase 206 tests: md5/sha1/sha256/crc32/filehash known vectors."""
import os
import tempfile

from mr import EvalError, run_source


def val(src, var):
    return run_source(src).env[var]


# Published test vectors for "abc" and the CRC check string.
assert val("h = md5('abc');", "h") == "900150983cd24fb0d6963f7d28e17f72"
assert val("h = sha1('abc');", "h") == \
    "a9993e364706816aba3e25717850c26c9cd0d89d"
assert val("h = sha256('abc');", "h") == (
    "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad")
assert val("h = md5('');", "h") == "d41d8cd98f00b204e9800998ecf8427e"
# Byte-vector input hashes the same bytes as the text.
assert val("h = md5([97 98 99]);", "h") == \
    "900150983cd24fb0d6963f7d28e17f72"

src = "[h, value] = crc32('123456789');"
assert val(src, "h") == "cbf43926"
assert val(src, "value")[0, 0] == 3421780262

with tempfile.TemporaryDirectory() as tmp:
    path = os.path.join(tmp, "data.bin")
    with open(path, "wb") as fh:
        fh.write(b"abc")
    assert val(f"h = filehash('{path}', 'md5');", "h") == \
        "900150983cd24fb0d6963f7d28e17f72"
    assert val(f"h = filehash('{path}');", "h") == (
        "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad")
    assert val(f"h = filehash('{path}', 'crc32');", "h") == "352441c2"

    for bad in ("md5([97 256]);", "md5([1.5 2]);",
                f"filehash('{path}', 'bogus');",
                f"filehash('{tmp}/missing.bin');"):
        try:
            run_source(bad)
            raise AssertionError(f"expected EvalError: {bad}")
        except EvalError:
            pass

print("test_ext_phase206: all passed")
