#!/usr/bin/env python3
"""Phase 999 tests: finalsmokesuite.  Independent references:
integral of sin over [0, pi] is 2, SHA-256('abc') starts
ba7816bf, solve of [[2,1],[1,3]] x = [5,10] is x = [1,3]."""
import hashlib

from mr import run_source, EvalError


def run(src):
    env = run_source(src).env
    return float(env["passed"][0, 0]), env["info"].data[0][0]


def field(info, name):
    return float(info[name][0, 0].real)


def expect_error(src):
    try:
        run_source(src)
    except EvalError:
        return
    raise AssertionError(f"expected EvalError: {src}")


passed, info = run("[passed, info] = finalsmokesuite();")
assert passed == 1
assert field(info, "nTotal") == 10 and field(info, "nPass") == 10
assert [r[0] for r in info["failed"].data] == []
checks = [r[0] for r in info["checks"].data]
assert checks[0] == "linear-solve"
assert "fft-parseval" in checks and "sha256-vector" in checks
errors = [float(v) for v in info["errors"][0]]
tolerances = [float(v) for v in info["tolerances"][0]]
assert all(e <= t for e, t in zip(errors, tolerances))
# Integral check is index 3: trapezoid error well under 1e-6
# but genuinely nonzero.
assert 0 < errors[3] < 1e-6
# Exact checks carry zero error.
assert errors[checks.index("sha256-vector")] == 0
assert errors[checks.index("sort-order")] == 0
# Independent anchor for the known vector used inside.
assert hashlib.sha256(b"abc").hexdigest().startswith("ba7816bf")
# A vanishing tolerance scale must fail the numerical checks
# while the exact ones still pass.
passed, info = run("[passed, info] = finalsmokesuite(1e-18);")
assert passed == 0
assert field(info, "nPass") < 10
failed = [r[0] for r in info["failed"].data]
assert "integral-sin" in failed
assert "sha256-vector" not in failed
# A generous scale passes again.
passed, info = run("[passed, info] = finalsmokesuite(1000);")
assert passed == 1 and field(info, "nPass") == 10
expect_error("[passed, info] = finalsmokesuite(0);")
expect_error("[passed, info] = finalsmokesuite(-1);")
expect_error("[passed, info] = finalsmokesuite('x');")
print("phase 999 finalsmokesuite: all tests passed")
