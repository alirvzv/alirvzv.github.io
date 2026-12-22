#!/usr/bin/env python3
"""Phase 963 tests: installscriptgen.  Each shell flavour is
checked for its pinned spec and its failure handling."""
from mr import run_source, EvalError


def run(src):
    env = run_source(src).env
    return env["s"], env["info"].data[0][0]


def field(info, name):
    return float(info[name][0, 0].real)


def expect_error(src):
    try:
        run_source(src)
    except EvalError:
        return
    raise AssertionError(f"expected EvalError: {src}")


s, info = run("[s, info] = installscriptgen('taraz', '1.61.0', 'sh');")
assert s.startswith("#!/bin/sh\n")
assert "set -eu" in s
assert '"taraz==1.61.0"' in s
assert "taraz --version" in s
assert info["filename"] == "install-taraz.sh"
assert info["spec"] == "taraz==1.61.0"
assert field(info, "nLines") == s.count("\n")
# Default kind is sh; a custom command name is honoured.
s, info = run(
    "[s, info] = installscriptgen('taraz', '1.61.0', 'sh', 'tz');")
assert "tz --version" in s and info["command"] == "tz"
s, info = run("[s, info] = installscriptgen('taraz', '1.61.0');")
assert info["kind"] == "sh"
s, info = run("[s, info] = installscriptgen('taraz', '1.61.0', 'ps1');")
assert "$ErrorActionPreference = 'Stop'" in s
assert '"taraz==1.61.0"' in s
assert info["filename"] == "install-taraz.ps1"
s, info = run("[s, info] = installscriptgen('taraz', '1.61.0', 'bat');")
assert s.startswith("@echo off")
assert "if errorlevel 1 exit /b 1" in s
assert info["filename"] == "install-taraz.bat"
# Shell injection through any field is refused.
expect_error("[s, info] = installscriptgen('x; rm -rf /', '1.0.0');")
expect_error("[s, info] = installscriptgen('taraz', '1.0.0$(id)');")
expect_error(
    "[s, info] = installscriptgen('taraz', '1.0.0', 'sh', 'a;id');")
expect_error("[s, info] = installscriptgen('taraz', '1.0.0', 'fish');")
print("phase 963 installscriptgen: all tests passed")
