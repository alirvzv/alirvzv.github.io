#!/usr/bin/env python3
"""Phase 205 tests: zip/unzip/tar/untar round trips and safety."""
import os
import tempfile
import zipfile

from mr import EvalError, run_source


def val(src, var):
    return run_source(src).env[var]


def cell_names(cell):
    return [row[0] for row in cell.data]


with tempfile.TemporaryDirectory() as tmp:
    a = os.path.join(tmp, "a.txt")
    b = os.path.join(tmp, "b.txt")
    with open(a, "w") as fh:
        fh.write("alpha")
    with open(b, "w") as fh:
        fh.write("beta")

    # zip two files, unzip elsewhere, contents survive.
    zpath = os.path.join(tmp, "bundle.zip")
    names = cell_names(val(f"names = zip('{zpath}', {{'{a}', '{b}'}});",
                           "names"))
    assert names == ["a.txt", "b.txt"]
    out = os.path.join(tmp, "out")
    names = cell_names(val(f"names = unzip('{zpath}', '{out}');", "names"))
    assert names == ["a.txt", "b.txt"]
    with open(os.path.join(out, "a.txt")) as fh:
        assert fh.read() == "alpha"

    # Extension is appended when missing.
    run_source(f"zip('{tmp}/noext', '{a}');")
    assert os.path.isfile(os.path.join(tmp, "noext.zip"))

    # A directory is archived recursively with its folder name kept.
    folder = os.path.join(tmp, "pkg")
    os.makedirs(os.path.join(folder, "sub"))
    with open(os.path.join(folder, "sub", "c.txt"), "w") as fh:
        fh.write("gamma")
    names = cell_names(val(f"names = zip('{tmp}/pkg.zip', '{folder}');",
                           "names"))
    assert names == [os.path.join("pkg", "sub", "c.txt")]

    # tar.gz round trip.
    tpath = os.path.join(tmp, "bundle.tar.gz")
    names = cell_names(val(f"names = tar('{tpath}', {{'{a}', '{b}'}});",
                           "names"))
    assert names == ["a.txt", "b.txt"]
    tout = os.path.join(tmp, "tout")
    names = cell_names(val(f"names = untar('{tpath}', '{tout}');", "names"))
    assert names == ["a.txt", "b.txt"]
    with open(os.path.join(tout, "b.txt")) as fh:
        assert fh.read() == "beta"

    # Path traversal inside an archive is refused, nothing escapes.
    evil = os.path.join(tmp, "evil.zip")
    with zipfile.ZipFile(evil, "w") as zf:
        zf.writestr("../escape.txt", "x")
    try:
        run_source(f"unzip('{evil}', '{tmp}/safe');")
        raise AssertionError("expected EvalError for traversal")
    except EvalError:
        pass
    assert not os.path.exists(os.path.join(tmp, "escape.txt"))

    notzip = os.path.join(tmp, "not.zip")
    with open(notzip, "w") as fh:
        fh.write("plain text")
    for bad in (f"zip('{tmp}/x.zip', '{tmp}/missing.txt');",
                f"unzip('{tmp}/missing.zip');",
                f"unzip('{notzip}', '{tmp}/o2');",
                f"tar('{tmp}/x.tar', '{tmp}/missing.txt');",
                f"untar('{notzip}', '{tmp}/o3');"):
        try:
            run_source(bad)
            raise AssertionError(f"expected EvalError: {bad}")
        except EvalError:
            pass

print("test_ext_phase205: all passed")
