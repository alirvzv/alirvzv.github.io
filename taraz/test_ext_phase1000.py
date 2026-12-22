#!/usr/bin/env python3
"""Phase 1000 tests: releasecertificate.  The signature is
recomputed independently with hashlib over the printed payload."""
import hashlib

from mr import run_source, EvalError

ABC_SHA = ("ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb"
           "410ff61f20015ad")


def run(src):
    env = run_source(src).env
    return env["md"], env["info"].data[0][0]


def field(info, name):
    return float(info[name][0, 0].real)


def expect_error(src):
    try:
        run_source(src)
    except EvalError:
        return
    raise AssertionError(f"expected EvalError: {src}")


assert hashlib.sha256(b"abc").hexdigest() == ABC_SHA
md, info = run(
    "[md, info] = releasecertificate('1.0.0-alpha.1', "
    f"'{ABC_SHA}', 100, '2026-12-22');")
assert field(info, "certified") == 1
assert info["verdict"] == "CERTIFIED"
assert info["version"] == "1.0.0-alpha.1"
assert info["artifactSha256"] == ABC_SHA
assert field(info, "testPassPct") == 100
expected_payload = (f"taraz-release|1.0.0-alpha.1|{ABC_SHA}|"
                    "100.00|2026-12-22|CERTIFIED")
assert info["payload"] == expected_payload
expected_sig = hashlib.sha256(
    expected_payload.encode("utf-8")).hexdigest()
assert info["signature"] == expected_sig
assert expected_sig in md and "CERTIFIED" in md
# 99 exactly certifies; 98.9 does not, and says so.
md, info = run(
    f"[md, info] = releasecertificate('1.0.0', '{ABC_SHA}', 99);")
assert field(info, "certified") == 1 and info["date"] == "undated"
md, info = run(
    f"[md, info] = releasecertificate('1.0.0', '{ABC_SHA}', "
    "98.9, '2026-12-22');")
assert field(info, "certified") == 0
assert info["verdict"] == "NOT CERTIFIED"
assert "NOT CERTIFIED" in md
# Uppercase artifact hash is normalised before signing.
md, info = run(
    "[md, info] = releasecertificate('1.0.0', "
    f"'{ABC_SHA.upper()}', 100, '2026-12-22');")
assert info["artifactSha256"] == ABC_SHA
expect_error(
    "[md, info] = releasecertificate('v1', "
    f"'{ABC_SHA}', 100);")
expect_error(
    "[md, info] = releasecertificate('1.0.0', 'abc123', 100);")
expect_error(
    "[md, info] = releasecertificate('1.0.0', "
    f"'{ABC_SHA}', 101);")
expect_error(
    "[md, info] = releasecertificate('1.0.0', "
    f"'{ABC_SHA}', 100, '2026-13-01');")
print("phase 1000 releasecertificate: all tests passed")
