#!/usr/bin/env python3
"""Phase 593 tests: hdf5.

Independent reference: the system libhdf5 (via ctypes) reads the
file we write and writes a file we read, when it is present.
"""
import ctypes
import os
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


def load_libhdf5():
    for name in ("libhdf5_serial.so.103", "libhdf5.so",
                 "libhdf5_serial.so"):
        try:
            lib = ctypes.CDLL(name)
            lib.H5open()
            return lib
        except OSError:
            continue
    return None


with tempfile.TemporaryDirectory() as td:
    p = os.path.join(td, "t.h5").replace("\\", "/")
    e = env("S = struct('grp', struct('mat', [1 2 3; 4 5 6], "
            "'label', 'hello'), 'n', 42, 'vec', [10 20 30], "
            "'flag', true); "
            f"[n, info] = hdf5('write', '{p}', S); "
            f"T = hdf5('read', '{p}');")
    with open(p, "rb") as fh:
        blob = fh.read()
    assert blob[:8] == b"\x89HDF\r\n\x1a\n"
    assert e["n"][0, 0] == len(blob)
    t = e["T"].data[0][0]
    assert np.array_equal(t["grp"].data[0][0]["mat"],
                          [[1, 2, 3], [4, 5, 6]])
    assert t["grp"].data[0][0]["label"] == "hello"
    assert t["n"][0, 0] == 42.0
    assert list(t["vec"].ravel()) == [10.0, 20.0, 30.0]
    assert bool(t["flag"][0, 0]) is True
    info = e["info"].data[0][0]
    assert info["datasets"][0, 0] == 5
    paths = [r["path"] for r in info["entries"].data[0]]
    assert "/grp/mat" in paths and "/n" in paths

    # Path read + info mode.
    e = env(f"M = hdf5('read', '{p}', '/grp/mat'); "
            f"info = hdf5('info', '{p}');")
    assert e["M"][1, 2] == 6.0
    assert e["info"].data[0][0]["groups"][0, 0] == 2
    expect_error(f"M = hdf5('read', '{p}', '/grp/nope');")

    # Attributes both ways, table and struct array reconstruction.
    p2 = os.path.join(td, "a.h5").replace("\\", "/")
    e = env("S = struct('data', struct('tarazData', [1 2], "
            "'tarazAttrs', struct('unit', 'm', 'scale', 2.5)), "
            "'tarazAttrs', struct('title', 'run 1')); "
            f"hdf5('write', '{p2}', S); T = hdf5('read', '{p2}');")
    t = e["T"].data[0][0]
    assert t["tarazAttrs"].data[0][0]["title"] == "run 1"
    d = t["data"].data[0][0]
    assert list(d["tarazData"].ravel()) == [1.0, 2.0]
    assert d["tarazAttrs"].data[0][0]["unit"] == "m"
    assert d["tarazAttrs"].data[0][0]["scale"][0, 0] == 2.5

    p3 = os.path.join(td, "tab.h5").replace("\\", "/")
    e = env("T = table([1; 2], [\"a\"; \"b\"], 'VariableNames', "
            "{'id', 's'}); "
            f"hdf5('write', '{p3}', struct('tab', T)); "
            f"U = hdf5('read', '{p3}');")
    tab = e["U"].data[0][0]["tab"]
    assert tab.names == ["id", "s"]
    assert list(tab.cols[0].ravel()) == [1.0, 2.0]
    assert tab.cols[1].data == [["a"], ["b"]]

    # Independent reference: libhdf5 reads our file, and writes
    # one that we read.
    lib = load_libhdf5()
    if lib is not None:
        hid = ctypes.c_int64
        for fn in ("H5Fopen", "H5Dopen2", "H5Dread", "H5Fcreate",
                   "H5Gcreate2", "H5Screate_simple", "H5Dcreate2",
                   "H5Acreate2", "H5Tcopy"):
            getattr(lib, fn).restype = hid

        def g(name):
            return ctypes.c_int64.in_dll(lib, name).value

        f = lib.H5Fopen(p.encode(), 0x0001, hid(0))  # RDONLY
        assert f > 0, "libhdf5 could not open our file"
        d = lib.H5Dopen2(hid(f), b"/grp/mat", hid(0))
        assert d > 0
        buf = (ctypes.c_double * 6)()
        rc = lib.H5Dread(hid(d), hid(g("H5T_NATIVE_DOUBLE_g")),
                         hid(0), hid(0), hid(0), buf)
        assert rc == 0
        assert list(buf) == [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]
        lib.H5Dclose(hid(d))
        assert lib.H5Fclose(hid(f)) == 0

        ref = os.path.join(td, "ref.h5")
        f = lib.H5Fcreate(ref.encode(), 0x0002, hid(0), hid(0))
        grp = lib.H5Gcreate2(hid(f), b"/grp", hid(0), hid(0),
                             hid(0))
        dims = (ctypes.c_uint64 * 2)(2, 3)
        sp = lib.H5Screate_simple(2, dims, None)
        d = lib.H5Dcreate2(hid(grp), b"mat",
                           hid(g("H5T_NATIVE_DOUBLE_g")), hid(sp),
                           hid(0), hid(0), hid(0))
        data = (ctypes.c_double * 6)(1, 2, 3, 4, 5, 6)
        assert lib.H5Dwrite(hid(d),
                            hid(g("H5T_NATIVE_DOUBLE_g")),
                            hid(0), hid(0), hid(0), data) == 0
        sp0 = lib.H5Screate_simple(0, None, None)
        d2 = lib.H5Dcreate2(hid(f), b"n",
                            hid(g("H5T_NATIVE_INT_g")), hid(sp0),
                            hid(0), hid(0), hid(0))
        v = (ctypes.c_int * 1)(42)
        assert lib.H5Dwrite(hid(d2), hid(g("H5T_NATIVE_INT_g")),
                            hid(0), hid(0), hid(0), v) == 0
        t_ = lib.H5Tcopy(hid(g("H5T_C_S1_g")))
        lib.H5Tset_size(hid(t_), ctypes.c_size_t(6))
        asp = lib.H5Screate_simple(0, None, None)
        at = lib.H5Acreate2(hid(grp), b"label", hid(t_),
                            hid(asp), hid(0), hid(0))
        assert lib.H5Awrite(hid(at), hid(t_), b"hello\x00") == 0
        for close, obj in ((lib.H5Aclose, at), (lib.H5Dclose, d),
                           (lib.H5Dclose, d2), (lib.H5Gclose, grp),
                           (lib.H5Sclose, sp), (lib.H5Sclose, sp0),
                           (lib.H5Sclose, asp), (lib.H5Tclose, t_)):
            close(hid(obj))
        assert lib.H5Fclose(hid(f)) == 0

        e = env(f"T = hdf5('read', '{ref.replace(chr(92), '/')}');")
        t = e["T"].data[0][0]
        assert np.array_equal(t["grp"].data[0][0]["mat"],
                              [[1, 2, 3], [4, 5, 6]])
        assert t["n"][0, 0] == 42.0
        grptarazAttrs = t["grp"].data[0][0]["tarazAttrs"].data[0][0]
        assert grptarazAttrs["label"] == "hello"

    expect_error(f"T = hdf5('read', '{p}.missing');")

example = mr.BUILTIN_HELP["hdf5"].split("مثال: ", 1)[1]
e = env(example)
assert e["T"].data[0][0]["grp"].data[0][0]["mat"][1, 1] == 4.0
print("phase 593 hdf5: all tests passed")
