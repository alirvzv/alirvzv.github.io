#!/usr/bin/env python3
"""Phase 962 tests: wheelbuild.  The archive is opened with
zipfile and every RECORD digest is recomputed independently."""
import base64
import hashlib
import io
import zipfile

from mr import run_source, EvalError


def run(src):
    env = run_source(src).env
    blob = bytes(int(x) for x in env["b"][0])
    return blob, env["info"].data[0][0]


def field(info, name):
    return float(info[name][0, 0].real)


def expect_error(src):
    try:
        run_source(src)
    except EvalError:
        return
    raise AssertionError(f"expected EvalError: {src}")


SRC = ("[b, info] = wheelbuild('taraz', '1.0.0', "
       "{'taraz/__init__.py=VERSION = 1', "
       "'taraz/core.py=def f(): return 2'});")
blob, info = run(SRC)
assert info["filename"] == "taraz-1.0.0-py3-none-any.whl"
assert field(info, "size") == len(blob)
assert field(info, "nFiles") == 2
assert info["sha256"] == hashlib.sha256(blob).hexdigest()
zf = zipfile.ZipFile(io.BytesIO(blob))
names = zf.namelist()
assert names == ["taraz-1.0.0.dist-info/METADATA",
                 "taraz-1.0.0.dist-info/WHEEL",
                 "taraz/__init__.py",
                 "taraz/core.py",
                 "taraz-1.0.0.dist-info/RECORD"]
assert zf.read("taraz/__init__.py") == b"VERSION = 1"
metadata = zf.read("taraz-1.0.0.dist-info/METADATA").decode()
assert "Name: taraz" in metadata and "Version: 1.0.0" in metadata
assert "Tag: py3-none-any" in zf.read(
    "taraz-1.0.0.dist-info/WHEEL").decode()
# Every RECORD line verifies against the archive contents.
record = zf.read("taraz-1.0.0.dist-info/RECORD").decode()
for line in record.strip().split("\n"):
    path, digest, size = line.rsplit(",", 2)
    if path.endswith("/RECORD"):
        assert digest == "" and size == ""
        continue
    data = zf.read(path)
    expected = "sha256=" + base64.urlsafe_b64encode(
        hashlib.sha256(data).digest()).rstrip(b"=").decode()
    assert digest == expected, path
    assert int(size) == len(data), path
# Identical inputs give byte-identical wheels.
blob2, _ = run(SRC)
assert blob2 == blob
# Name normalisation: dashes become underscores in the filename.
_, info = run("[b, info] = wheelbuild('my-pkg', '0.1', "
              "{'my_pkg/__init__.py='});")
assert info["filename"] == "my_pkg-0.1-py3-none-any.whl"
expect_error("[b, info] = wheelbuild('taraz', '1.0.0', "
             "{'../evil.py=x'});")
expect_error("[b, info] = wheelbuild('taraz', '1.0.0', "
             "{'a.py=1', 'a.py=2'});")
expect_error("[b, info] = wheelbuild('taraz', '1.0.0', {'a.py'});")
expect_error("[b, info] = wheelbuild('bad name', '1.0.0', {'a.py=1'});")
print("phase 962 wheelbuild: all tests passed")
