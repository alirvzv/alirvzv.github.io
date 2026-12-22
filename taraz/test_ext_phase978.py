#!/usr/bin/env python3
"""Phase 978 tests: uninstallplan keep/remove decisions."""
from mr import run_source, EvalError


def run(src):
    env = run_source(src).env
    return env["p"], env["info"].data[0][0]


def expect_error(src):
    try:
        run_source(src)
    except EvalError:
        return
    raise AssertionError(f"expected EvalError: {src}")


plan, info = run(
    "[p, info] = uninstallplan('taraz', {"
    "'taraz/mr.py,sha256=abc,1000', "
    "'taraz/__pycache__/mr.cpython-312.pyc,sha256=def,500', "
    "'taraz-1.61.0.dist-info/RECORD,,', "
    "'config/taraz.toml,sha256=ghi,20', "
    "'../outside.py,sha256=jkl,10', "
    "'shared/common.py,sha256=mno,30'});")
assert info["command"] == "pip uninstall -y taraz"
assert float(info["nRemove"][0, 0].real) == 3
assert float(info["nKeep"][0, 0].real) == 3
# Freed bytes: 1000 + 500 + 0 (RECORD line has no size).
assert float(info["bytesFreed"][0, 0].real) == 1500
remove = [r[0] for r in info["remove"].data]
# Deepest first: __pycache__ (2 slashes) before the rest.
assert remove[0] == "taraz/__pycache__/mr.cpython-312.pyc"
assert set(remove[1:]) == {"taraz/mr.py",
                           "taraz-1.61.0.dist-info/RECORD"}
keep = [r[0] for r in info["keep"].data]
assert keep == ["../outside.py (outside prefix)",
                "config/taraz.toml (user data)",
                "shared/common.py (shared)"]
assert plan.startswith("# Clean uninstall plan for taraz\n"
                       "pip uninstall -y taraz\n")
assert "remove taraz/mr.py" in plan
assert "keep config/taraz.toml (user data)" in plan
# Plain paths without RECORD fields also work; duplicates merge.
plan, info = run("[p, info] = uninstallplan('taraz', "
                  "{'taraz/mr.py', 'taraz/mr.py', '/etc/passwd'});")
assert float(info["nRemove"][0, 0].real) == 1
assert float(info["nKeep"][0, 0].real) == 1
assert [r[0] for r in info["keep"].data] == [
    "/etc/passwd (outside prefix)"]
expect_error("[p, info] = uninstallplan('bad name', {'a.py'});")
expect_error("[p, info] = uninstallplan('taraz', {});")
print("phase 978 uninstallplan: all tests passed")
