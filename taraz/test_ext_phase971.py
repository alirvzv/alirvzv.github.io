#!/usr/bin/env python3
"""Phase 971 tests: oneclickinstall (sh + PowerShell bundle)."""
from mr import run_source, EvalError


def run(src):
    env = run_source(src).env
    return env["sh"], env["info"].data[0][0]


def expect_error(src):
    try:
        run_source(src)
    except EvalError:
        return
    raise AssertionError(f"expected EvalError: {src}")


sh, info = run("[sh, info] = oneclickinstall('taraz', '1.61.0');")
assert sh.startswith("#!/bin/sh\n")
assert "set -eu" in sh
assert "sys.version_info >= (3, 10)" in sh
assert '"$PYTHON" -m venv "$VENV"' in sh
assert '[ -x "$VENV/bin/python" ]' in sh  # idempotent reuse
assert 'pip install --upgrade "taraz==1.61.0"' in sh
assert '"$VENV/bin/taraz" --version' in sh
assert "--hash" not in sh
ps1 = info["ps1"]
assert "$ErrorActionPreference = 'Stop'" in ps1
assert "Scripts\\python.exe" in ps1
assert 'pip install --upgrade "taraz==1.61.0"' in ps1
assert "Scripts\\taraz.exe" in ps1
assert info["shFilename"] == "install-taraz.sh"
assert info["ps1Filename"] == "install-taraz.ps1"
assert info["spec"] == "taraz==1.61.0"
assert float(info["hashPinned"][0, 0].real) == 0
assert info["minPython"] == "3.10"
steps = [r[0] for r in info["steps"].data]
assert steps == ["python>=3.10", "venv", "pip-upgrade",
                 "pinned-install", "smoke-version"]
# Hash-pinned variant carries the hash in both shells.
sha = "a" * 64
sh, info = run(
    f"[sh, info] = oneclickinstall('taraz', '1.61.0', '{sha}');")
assert f"--hash=sha256:{sha}" in sh
assert f"--hash=sha256:{sha}" in info["ps1"]
assert float(info["hashPinned"][0, 0].real) == 1
expect_error("[sh, info] = oneclickinstall('taraz; rm -rf /', '1.0.0');")
expect_error("[sh, info] = oneclickinstall('taraz', 'latest');")
expect_error("[sh, info] = oneclickinstall('taraz', '1.0.0', 'xyz');")
print("phase 971 oneclickinstall: all tests passed")
