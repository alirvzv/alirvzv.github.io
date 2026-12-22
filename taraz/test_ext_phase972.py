#!/usr/bin/env python3
"""Phase 972 tests: sdistbuild, verified with tarfile/gzip."""
import hashlib
import io
import tarfile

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


SRC = ("[b, info] = sdistbuild('taraz', '1.61.0', "
       "{'mr.py=# core', 'README.md=# Taraz'});")
blob, info = run(SRC)
assert info["filename"] == "taraz-1.61.0.tar.gz"
assert info["root"] == "taraz-1.61.0"
assert float(info["nFiles"][0, 0].real) == 4  # 2 given + 2 made
assert float(info["size"][0, 0].real) == len(blob)
assert info["sha256"] == hashlib.sha256(blob).hexdigest()
assert blob[:3] == b"\x1f\x8b\x08"
assert blob[4:8] == b"\x00\x00\x00\x00"  # gzip mtime 0
tf = tarfile.open(fileobj=io.BytesIO(blob), mode="r:gz")
members = tf.getmembers()
assert [m.name for m in members] == [
    "taraz-1.61.0/PKG-INFO", "taraz-1.61.0/README.md",
    "taraz-1.61.0/mr.py", "taraz-1.61.0/pyproject.toml"]
for m in members:
    assert m.mtime == 0 and m.uid == 0 and m.gid == 0
    assert m.mode == 0o644
assert tf.extractfile("taraz-1.61.0/mr.py").read() == b"# core"
pkg = tf.extractfile("taraz-1.61.0/PKG-INFO").read().decode()
assert "Name: taraz" in pkg and "Version: 1.61.0" in pkg
proj = tf.extractfile(
    "taraz-1.61.0/pyproject.toml").read().decode()
assert 'name = "taraz"' in proj and 'version = "1.61.0"' in proj
gen = [r[0] for r in info["generated"].data]
assert gen == ["PKG-INFO", "pyproject.toml"]
blob2, _ = run(SRC)
assert blob2 == blob  # deterministic
# Supplied PKG-INFO/pyproject are kept, nothing generated.
_, info = run("[b, info] = sdistbuild('taraz', '1.0', "
              "{'PKG-INFO=Name: taraz', 'pyproject.toml=[project]'});")
assert float(info["nFiles"][0, 0].real) == 2
assert info["generated"].data == []
expect_error("[b, info] = sdistbuild('taraz', '1.0', {'../x.py=1'});")
expect_error("[b, info] = sdistbuild('taraz', '1.0', {'a.py=1', 'a.py=2'});")
expect_error("[b, info] = sdistbuild('bad name', '1.0', {'a.py=1'});")
print("phase 972 sdistbuild: all tests passed")
