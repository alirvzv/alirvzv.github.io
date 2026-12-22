#!/usr/bin/env python3
"""Phase 228 tests: yamlread / yamlwrite round trip."""
import os
import tempfile
import numpy as np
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
    path = os.path.join(td, "cfg.yml").replace("\\", "/")
    with open(path, "w", encoding="utf-8") as fh:
        fh.write(
            "# config\n"
            "name: permia\n"
            "port: 8080\n"
            "ratio: 0.75\n"
            "debug: true\n"
            "nothing: null\n"
            "tags:\n"
            "  - alpha\n"
            "  - beta\n"
            "limits: [1, 2, 3]\n"
            "server:\n"
            "  host: localhost\n"
            "  retries: 3\n"
            "users:\n"
            "  - id: 1\n"
            "    role: admin\n"
            "  - id: 2\n"
            "    role: guest\n")
    e = env(f"S=yamlread('{path}');")
    d = e["S"].data[0][0]
    assert d["name"] == "permia"
    assert d["port"][0, 0] == 8080 and d["ratio"][0, 0] == 0.75
    assert bool(d["debug"][0, 0]) is True
    assert d["nothing"].size == 0
    assert [c for c in d["tags"].data[0]] == ["alpha", "beta"]
    assert np.allclose(d["limits"], [[1, 2, 3]])
    assert d["server"].data[0][0]["host"] == "localhost"
    assert d["server"].data[0][0]["retries"][0, 0] == 3
    users = d["users"]
    assert users.shape == (1, 2)
    assert users.data[0][1]["id"][0, 0] == 2
    assert users.data[0][0]["role"] == "admin"

    # Round trip: write a struct, read it back, compare fields.
    out = os.path.join(td, "out.yml").replace("\\", "/")
    e = env(f"S=struct('a',1,'b',[1 2],'c','x y');"
            f"n=yamlwrite('{out}',S);T=yamlread('{out}');")
    assert e["n"][0, 0] > 0
    t = e["T"].data[0][0]
    assert t["a"][0, 0] == 1 and np.allclose(t["b"], [[1, 2]])
    assert t["c"] == "x y"
    with open(out, encoding="utf-8") as fh:
        assert fh.read().startswith("a: 1\n")

    # Bad indentation and a missing file are clear errors.
    bad = os.path.join(td, "bad.yml").replace("\\", "/")
    with open(bad, "w", encoding="utf-8") as fh:
        fh.write("a:\n  b: 1\n c: 2\n")
    expect_error(f"yamlread('{bad}');")
    dup = os.path.join(td, "dup.yml").replace("\\", "/")
    with open(dup, "w", encoding="utf-8") as fh:
        fh.write("a: 1\na: 2\n")
    expect_error(f"yamlread('{dup}');")

expect_error("yamlread('no_such_file_zzz.yml');")
expect_error("yamlwrite('/no_such_dir_zzz/x.yml', 1);")
print("phase228 ok")
