#!/usr/bin/env python3
"""Phase 979 tests: portablezip verified with zipfile/hashlib."""
import hashlib
import io
import zipfile

from mr import run_source, EvalError


def run(src):
    env = run_source(src).env
    return bytes(int(x) for x in env["b"][0]), env["info"].data[0][0]


def expect_error(src):
    try:
        run_source(src)
    except EvalError:
        return
    raise AssertionError(f"expected EvalError: {src}")


SRC = ("[b, info] = portablezip('taraz', '1.61.0', "
       "{'taraz/__init__.py=VERSION = 1'});")
blob, info = run(SRC)
assert info["filename"] == "taraz-1.61.0-portable.zip"
assert info["root"] == "taraz-1.61.0"
assert float(info["nFiles"][0, 0].real) == 5  # 1 + 3 + manifest
assert info["sha256"] == hashlib.sha256(blob).hexdigest()
zf = zipfile.ZipFile(io.BytesIO(blob))
names = zf.namelist()
assert names == ["taraz-1.61.0/MANIFEST.sha256",
                 "taraz-1.61.0/README-PORTABLE.txt",
                 "taraz-1.61.0/run.bat",
                 "taraz-1.61.0/run.sh",
                 "taraz-1.61.0/taraz/__init__.py"]
run_sh = zf.getinfo("taraz-1.61.0/run.sh")
assert (run_sh.external_attr >> 16) == 0o755
assert (zf.getinfo("taraz-1.61.0/run.bat")
        .external_attr >> 16) == 0o644
assert b"python3" in zf.read("taraz-1.61.0/run.sh")
assert b"-m taraz" in zf.read("taraz-1.61.0/run.sh")
assert b"-m taraz" in zf.read("taraz-1.61.0/run.bat")
# Every manifest line verifies against the archive.
manifest = zf.read(
    "taraz-1.61.0/MANIFEST.sha256").decode().strip().split("\n")
assert len(manifest) == 4
for line in manifest:
    digest, path = line.split("  ", 1)
    data = zf.read(f"taraz-1.61.0/{path}")
    assert digest == hashlib.sha256(data).hexdigest(), path
blob2, _ = run(SRC)
assert blob2 == blob
expect_error("[b, info] = portablezip('taraz', '1.0', {'run.sh=x'});")
expect_error("[b, info] = portablezip('taraz', '1.0', {'../x.py=1'});")
expect_error("[b, info] = portablezip('taraz', '1.0', {'a.py'});")
print("phase 979 portablezip: all tests passed")
